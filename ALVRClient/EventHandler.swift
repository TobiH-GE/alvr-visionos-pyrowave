//
//  EventHandler.swift
//
// ALVR client framework glue code, this thread is basically
// always running and includes a self-managing watchdog to
// ensure it is always running.
//
// Other notable things include:
// - mDNS/Bonjour management (handleMdnsBroadcasts)
// - Connection flavor text and versioning info for Entry UI
// - The main event thread (handleAlvrEvents)
//

import Foundation
import Metal
import VideoToolbox
import os
import Combine
import AVKit
import Foundation
import Network
import UIKit

final class OutgoingWorker {
    private var currentIdxLock = NSCondition()
    private var condition = [NSCondition(), NSCondition(), NSCondition()]
    private var pendingWork: [(() -> Void)?] = [nil, nil, nil]
    private var shouldStop = false
    private var outgoingThreads: [Thread?] = [nil, nil, nil]
    private var currentIdx: Int = 0
    private var name: String = ""

    init(_ name: String = "") {
        self.name = name
        restartWorkers()
    }

    func enqueue(_ work: @escaping () -> Void) {
        currentIdxLock.lock()
        
        if shouldStop {
            restartWorkers()
        }
        
        condition[currentIdx].lock()
        pendingWork[currentIdx] = work
        condition[currentIdx].signal()
        condition[currentIdx].unlock()
        
        currentIdx = (currentIdx + 1) % 3
        currentIdxLock.unlock()
    }

    private func threadMain(_ idx: Int) {
        print((Thread.current.name ?? "OutgoingWorker Unknown") + " starting.")
        condition[idx].lock()
        while !shouldStop {
            while pendingWork[idx] == nil {
                condition[idx].wait()
                if shouldStop {
                    break
                }
            }
            let work = pendingWork[idx]!
            pendingWork[idx] = nil
            condition[idx].unlock()

            work()

            condition[idx].lock()
        }
        print((Thread.current.name ?? "OutgoingWorker Unknown") + " stopped.")
        condition[idx].unlock()
    }
    
    func stopWorkers() {
        print("Stopping all OutgoingWorkers.")
        currentIdxLock.lock()
        shouldStop = true
        for i in 0..<3 {
            outgoingThreads[i]?.cancel()
        }
        currentIdxLock.unlock()
    }
    
    func restartWorkers() {
        print("Starting all OutgoingWorkers.")
        currentIdxLock.lock()
        for i in 0..<3 {
            outgoingThreads[i] = Thread {
                self.threadMain(i)
            }
            outgoingThreads[i]?.qualityOfService = .userInteractive
            outgoingThreads[i]?.name = self.name + " " + String(i)
            outgoingThreads[i]?.start()
            
            pendingWork[i] = nil
            condition[i] = NSCondition()
        }
        
        shouldStop = false
        currentIdxLock.unlock()
    }
}

class EventHandler: ObservableObject {
    static let shared = EventHandler()

    var outgoingWorker : OutgoingWorker = OutgoingWorker("Outgoing Data")
    var trackingWorker : OutgoingWorker = OutgoingWorker("Tracking Worker")
    var eventsThread : Thread?
    var eventsWatchThread : Thread?
        
    var alvrInitialized = false
    var streamingActive = false
    
    
    @Published var connectionState: ConnectionState = .disconnected
    @Published var hostname: String = ""
    @Published var IP: String = ""
    @Published var alvrVersion: String = ""
    @Published var hostAlvrVersion: String = ""
    @Published var connectionFlavorText: String = ""
    
    var hostAlvrMajor = 20
    var hostAlvrMinor = 11
    var hostAlvrRevision = 0
    
    var renderStarted = false
    
    var inputRunning = false
    var vtDecompressionSession:VTDecompressionSession? = nil
    // Streamer setting "Encode eyes separately": the right half's decoder; the left half uses
    // vtDecompressionSession. splitEyes once such halves arrive.
    var vtDecompressionSessionRight: VTDecompressionSession? = nil
    var splitEyes = false
    // Used instead of vtDecompressionSession when the stream is PyroWave.
    var pyroWaveDecoder: PyroWaveDecoder? = nil
    var lastPyroWaveTimestamp: UInt64 = 0
    // Frame interpolation for VideoToolbox streams (HEVC, H.264, AV1): made with the first motion
    // packet once the stream's size is known. PyroWave streams have their decoder's.
    var videoFrameExtrapolation: FrameExtrapolation? = nil
    // The frames that began arriving last and the one before it, for the streamer's motion vectors.
    var lastVideoFrameTimestamp: UInt64 = 0
    var previousVideoFrameTimestamp: UInt64 = 0
    var frameExtrapolation: FrameExtrapolation? {
        pyroWaveDecoder?.frameExtrapolation ?? videoFrameExtrapolation
    }
    // The frame decoded last (under frameQueueLock), the previous one for the in-between made
    // ahead of the next (FrameExtrapolation.noteDecoded).
    private var lastDecodedFrame: QueuedFrame?
    var lastForcedResetTimestamp: UInt64 = 0
    var videoFormat:CMFormatDescription? = nil
    var currentCodec: Int = -1
    var av1InstantiatedForReal = false
    var frameQueueLock = NSObject()

    var frameQueue = [QueuedFrame]()
    var frameQueueLastTimestamp: UInt64 = 0
    var frameQueueLastImageBuffer: CVImageBuffer? = nil
    var lastQueuedFrame: QueuedFrame? = nil
    var lastQueuedFramePose: simd_float4x4? = nil
    var lastRequestedTimestamp: UInt64 = 0
    var lastSubmittedTimestamp: UInt64 = 0
    var lastIpd: Float = -1
    var viewTransforms: [simd_float4x4] = [matrix_identity_float4x4, matrix_identity_float4x4]
    var viewFovs: [AlvrFov] = [AlvrFov(left: -1.0471973, right: 0.7853982, up: 0.7853982, down: -0.8726632), AlvrFov(left: -0.7853982, right: 1.0471973, up: 0.7853982, down: -0.8726632)]
    var sentViewTangents: [simd_float4] = [simd_float4(1.73205, 1.0, 1.0, 1.19175), simd_float4(1.0, 1.73205, 1.0, 1.19175)]
    var realViewTangents: [simd_float4] = [simd_float4(1.73205, 1.0, 1.0, 1.19175), simd_float4(1.0, 1.73205, 1.0, 1.19175)]

    var framesSinceLastIDR:Int = 0
    var framesSinceLastDecode:Int = 0

    var streamEvent: AlvrEvent? = nil
    
    var framesRendered:Int = 0
    var totalFramesRendered:Int = 0
    var eventHeartbeat:Int = 0
    var lastEventHeartbeat:Int = -1
    
    var timeLastSentPeriodicUpdatedValues: Double = 0.0
    var timeLastSentMdnsBroadcast: Double = 0.0
    var timeLastCheckedBackgrounded: Double = 0.0
    var timeLastAlvrEvent: Double = 0.0
    var timeLastFrameGot: Double = 0.0
    var timeLastFrameSent: Double = 0.0
    var timeLastFrameDecoded: Double = 0.0
    var numberOfEventThreadRestarts: Int = 0
    var mdnsListener: NWListener? = nil
    var mdnsListenerRegistered = false
    
    var stutterSampleStart = 0.0
    var stutterEventsCounted = 0
    var lastStutterTime = 0.0
    var audioIsOff = false
    var needsEncoderReset = true
    var encodingGamma: Float = 1.0
    var enableHdr = false
    
    init() {}
    
    func initializeAlvr() {
        fixAudioForDirectStereo()
        if !alvrInitialized {
            print("Initialize ALVR")
            alvrInitialized = true
            var refreshRates:[Float] = [100, 96, 90]

            // HACK: Detect hardware type
            if VTIsHardwareDecodeSupported(kCMVideoCodecType_AV1) {
                refreshRates = [120, 100, 96, 90]
            }
            // 45: the streamer (Preferred FPS 45) runs SteamVR and the game at 45 fps, the display
            // stays at 90 Hz (VideoHandler.applyRefreshRate) and Frame Interpolation fills in.
            refreshRates.append(45)
            // 50: the same at 100 Hz, for rooms where visionOS runs the display at 100 Hz anyway
            // (50 Hz flicker from artificial light). Without it here the streamer's Preferred FPS
            // 50 fell back to 45 ("Chosen refresh rate not supported", 2026-10-09).
            refreshRates.append(50)
            // 48: the same at 96 Hz. 30, 32 and 33.3: three displays per frame at 90, 96 and
            // 100 Hz (the streamer's "Frame generation" 3x divides its Preferred FPS by three).
            refreshRates.append(48)
            refreshRates.append(30)
            refreshRates.append(32)
            refreshRates.append(100.0 / 3.0)

            let capabilities = AlvrClientCapabilities(default_view_width: UInt32(renderWidth*2), default_view_height: UInt32(renderHeight*2), refresh_rates: refreshRates, refresh_rates_count: UInt64(refreshRates.count), foveated_encoding: true, encoder_high_profile: true, encoder_10_bits: true, encoder_av1: VTIsHardwareDecodeSupported(kCMVideoCodecType_AV1), encoder_pyrowave: PyroWaveDecoder.isSupported(), prefer_10bit: true, prefer_full_range: true, preferred_encoding_gamma: 1.5, prefer_hdr: false)
            alvr_initialize(/*capabilities=*/capabilities)
            alvr_initialize_logging()
            alvr_set_decoder_input_callback(nil, { data in return EventHandler.shared.handleNals(frameData: data) })
            alvr_resume()
        }
    }
    
    // Starts the EventHandler thread.
    func start() {
        alvr_resume()

        fixAudioForDirectStereo()
        if !inputRunning {
            print("Starting event thread")
            inputRunning = true
            eventsThread = Thread {
                self.handleAlvrEvents()
            }
            eventsThread?.qualityOfService = .userInteractive
            eventsThread?.name = "Events Thread"
            eventsThread?.start()
            
            eventsWatchThread = Thread {
                self.eventsWatchdog()
            }
            eventsThread?.qualityOfService = .background
            eventsWatchThread?.name = "Events Watchdog Thread"
            eventsWatchThread?.start()
            
            //outgoingWorker.restartWorkers()
        }
    }
    
    // Stops the EventHandler thread stream.
    func stop() {
        print("EventHandler.Stop")
        streamingActive = false
        vtDecompressionSession = nil
        pyroWaveDecoder = nil
        vtDecompressionSessionRight = nil
        splitEyes = false
        multiviewLogged = false
        videoFrameExtrapolation = nil
        lastVideoFrameTimestamp = 0
        previousVideoFrameTimestamp = 0
        videoFormat = nil
        lastRequestedTimestamp = 0
        lastSubmittedTimestamp = 0
        framesRendered = 0
        framesSinceLastIDR = 0
        framesSinceLastDecode = 0
        lastIpd = -1
        lastQueuedFrame = nil
        
        //outgoingWorker.stopWorkers()
        
        updateConnectionState(.disconnected)
    }
    
    // Currently unused
    func handleHeadsetRemovedOrReentry() {
        print("EventHandler.handleHeadsetRemovedOrReentry")
        lastIpd = -1
        framesRendered = 0
        framesSinceLastIDR = 0
        framesSinceLastDecode = 0
        lastRequestedTimestamp = 0
        lastSubmittedTimestamp = 0
        lastQueuedFrame = nil
    }
    
    // Various hacks to be performed when the headset is removed or the app is exiting.
    func handleHeadsetRemoved() {
        preventAudioCracklingOnExit()
        // Hand the Steam Controller back to the system on the way out, for the
        // same reason the audio session is torn down here: leaving it out of
        // lizard mode while nobody is looking at the app means its trackpads
        // quietly drive the desktop instead.
        InputDebugSession.shared.suspend()
        SteamControllerManager.shared.stop(.streaming)
    }

    // Various hacks to be performed when the headset is donned and VR is entering.
    func handleHeadsetEntered() {
        fixAudioForDirectStereo()
        InputDebugSession.shared.resume()
        SteamControllerManager.shared.start(.streaming)
        Task {
            await WorldTracker.shared.initializeAr()
        }
    }
    
    // To be called when rendering is starting
    func handleRenderStarted() {
        // Prevent event thread rebooting if we can
        timeLastAlvrEvent = CACurrentMediaTime()
        timeLastFrameGot = CACurrentMediaTime()
        timeLastFrameSent = CACurrentMediaTime()
        timeLastFrameDecoded = CACurrentMediaTime()
    }

    // Ensure that the audio session is direct stereo, so that SteamVR can handle
    // all the fancy effects as it pleases.
    // Also ensures that the microphone uses the right noise cancellation.
    func fixAudioForDirectStereo() {
        audioIsOff = false
        let audioSession = AVAudioSession.sharedInstance()
        do {
            try audioSession.setActive(true)
            try audioSession.setCategory(.playAndRecord, options: [.mixWithOthers, .allowBluetoothA2DP, .allowAirPlay])
            try audioSession.setMode(.voiceChat)
            try audioSession.setPreferredOutputNumberOfChannels(2)
            try audioSession.setIntendedSpatialExperience(.bypassed)
        } catch {
            print("Failed to set the audio session configuration?")
        }
    }
    
    // On visionOS 1, the app would have audio crackling on exiting, so
    // we avoid it by quickly shutting off the audio on exit.
    func preventAudioCracklingOnExit() {
        if audioIsOff {
            return
        }
        audioIsOff = true
        let audioSession = AVAudioSession.sharedInstance()
        do {
            try audioSession.setActive(false)
        } catch {
            print("Failed to set the audio session configuration? \(error)")
        }
    }

    // Handle mDNS broadcasts, should be called periodically (1-5s)
    func handleMdnsBroadcasts() {
        // HACK: Some mDNS clients seem to only see edge updates (ie, when a client appears/disappears)
        // so we just create/destroy this every 2s until we're streaming.
        timeLastSentMdnsBroadcast = CACurrentMediaTime()
        if mdnsListener != nil {
            mdnsListener!.cancel()
            mdnsListener = nil
            mdnsListenerRegistered = false
        }

        if mdnsListener == nil && !streamingActive {
            do {
                mdnsListener = try NWListener(using: .tcp)
            } catch {
                mdnsListener = nil
                print("Failed to create mDNS NWListener?")
            }
            
            if let listener = mdnsListener {
                let txtRecord = NWTXTRecord(["protocol" : getMdnsProtocolId(), "device_id" : getHostname(), "salt" : CACurrentMediaTime().description])
                listener.service = NWListener.Service(name: "ALVR Apple Vision Pro", type: getMdnsService(), txtRecord: txtRecord)

                // Handle errors if any
                listener.stateUpdateHandler = { newState in
                    switch newState {
                    case .ready:
                        print("mDNS listener is ready")
                    case .waiting(let error):
                        print("mDNS listener is waiting with error: \(error)")
                    case .failed(let error):
                        print("mDNS listener failed with error: \(error)")
                    default:
                        break
                    }
                    self.timeLastSentMdnsBroadcast = CACurrentMediaTime()
                }
                listener.serviceRegistrationUpdateHandler = { change in
                    print("mDNS registration updated:", change)
                    self.timeLastSentMdnsBroadcast = CACurrentMediaTime()
                    self.mdnsListenerRegistered = true
                }
                listener.newConnectionHandler = { connection in
                    connection.cancel()
                }

                listener.start(queue: DispatchQueue.global(qos: .background))
            }
        }
    }

    // Data which only needs to be sent periodically, such as battery percentage
    func handlePeriodicUpdatedValues() {
        if !UIDevice.current.isBatteryMonitoringEnabled {
            UIDevice.current.isBatteryMonitoringEnabled = true
        }
        let batteryLevel = UIDevice.current.batteryLevel
        let isCharging = UIDevice.current.batteryState == .charging
        if streamingActive {
            alvr_send_battery(WorldTracker.deviceIdHead, batteryLevel, isCharging)
            alvr_send_battery(WorldTracker.deviceIdLeftHand, WorldTracker.shared.leftControllerBatteryPercent, WorldTracker.shared.leftControllerBatteryIsCharging)
            alvr_send_battery(WorldTracker.deviceIdRightHand, WorldTracker.shared.rightControllerBatteryPercent, WorldTracker.shared.rightControllerBatteryIsCharging)
        }
        
        timeLastSentPeriodicUpdatedValues = CACurrentMediaTime()
    }
    
    // Make sure the event thread is always running, sometimes it gets lost.
    func eventsWatchdog() {
        while true {
            if eventHeartbeat == lastEventHeartbeat {
                if (renderStarted && numberOfEventThreadRestarts > 3) || numberOfEventThreadRestarts > 10 {
                    pyroLog("Event thread is MIA, exiting")
                    exit(0)
                }
                else {
                    pyroLog("Event thread is MIA, restarting event thread")
                    /*eventsThread = Thread {
                        self.handleAlvrEvents()
                    }
                    eventsThread?.name = "Events Thread"
                    eventsThread?.start()
                    numberOfEventThreadRestarts += 1*/
                }
            }
            
            DispatchQueue.main.async {
                let state = UIApplication.shared.applicationState
                if state == .background {
                    print("App in background, exiting")
                    if let service = self.mdnsListener {
                        service.cancel()
                        self.mdnsListener = nil
                    }
                    exit(0)
                }
            }
            
            lastEventHeartbeat = eventHeartbeat
            for _ in 0...5 {
                usleep(1000*1000)
            }
        }
    }
    
    func resetEncoding() {
        needsEncoderReset = true
    }
    
    // Poll for NALs and and, when decoded, add them to the frameQueue
    func handleNals(frameData: AlvrVideoFrameData) -> Bool {
        var retVal = true
        self.timeLastFrameGot = CACurrentMediaTime()
        
        // Prevent NAL buildup
        if !self.renderStarted {
            //VideoHandler.abandonAllPendingNals()
            retVal = true
            return retVal
        }
        
        if self.needsEncoderReset {
            self.needsEncoderReset = false
            print("Resetting encoder")
            retVal = false
            return retVal
        }
        
        let timestamp = frameData.timestamp_ns

        // PyroWave arrives as many small packets per frame, each handed to the decoder the
        // moment it arrives; frames come back through queueDecodedFrame once decoded.
        if currentCodec == ALVR_CODEC_PYRO_WAVE.rawValue, let pyroWaveDecoder = self.pyroWaveDecoder {
            if timestamp != lastPyroWaveTimestamp {
                lastPyroWaveTimestamp = timestamp
                if ALVRClientApp.gStore.settings.showPerformanceHud {
                    PerformanceTracker.shared.recordReceive(timestampNs: timestamp)
                }
            }
            pyroWaveDecoder.receive(packet: UnsafeRawBufferPointer(start: frameData.buffer_ptr, count: Int(frameData.buffer_size)), timestamp: timestamp)
            return true
        }

        // The streamer's motion vectors and motion choice (FrameMotion.h there): extra packets with
        // the frame's timestamp, ahead of the frame, marked by 0xffff in their first two bytes (no
        // start code or OBU header begins so). Never for VideoToolbox.
        let packet = UnsafeRawBufferPointer(start: frameData.buffer_ptr, count: Int(frameData.buffer_size))
        if packet.count >= 2, packet[0] == 0xff, packet[1] == 0xff {
            receiveVideoMotion(packet: packet, timestamp: timestamp)
            return true
        }
        if timestamp != lastVideoFrameTimestamp {
            previousVideoFrameTimestamp = lastVideoFrameTimestamp
            lastVideoFrameTimestamp = timestamp
        }

        if ALVRClientApp.gStore.settings.showPerformanceHud {
            PerformanceTracker.shared.recordReceive(timestampNs: timestamp)
        }
        var nal = UnsafeMutableBufferPointer<UInt8>(start: UnsafeMutablePointer(mutating: frameData.buffer_ptr), count: Int(frameData.buffer_size))
        // Streamer setting "Encode eyes separately" (NVENC, H.264/HEVC): each eye's half comes as a
        // packet of its own behind 0xff 0xfe 0x00 <eye>, the left one first; each is decoded the
        // moment it is in, on a decoder of its own, and the frame is queued once both are done.
        var eye = -1
        if nal.count > 4, nal[0] == 0xff, nal[1] == 0xfe, nal[2] == 0, nal[3] < 2 {
            eye = Int(nal[3])
            nal = UnsafeMutableBufferPointer(rebasing: nal[4...])
            splitEyes = true
        }

        objc_sync_enter(self.frameQueueLock)
        self.framesSinceLastIDR += 1

        // If we're receiving NALs timestamped from >400ms ago, stop decoding them
        // to prevent a cascade of needless decoding lag
        let ns_diff_from_last_req_ts = self.lastRequestedTimestamp > timestamp ? self.lastRequestedTimestamp &- timestamp : 0
        let lagSpiked = (ns_diff_from_last_req_ts > 1000*1000*600 && self.framesSinceLastIDR > Int(refreshRate*2))
        
        if CACurrentMediaTime() - self.stutterSampleStart >= 60.0 {
            print("Stuttter events in the last minute:", self.stutterEventsCounted)
            self.stutterSampleStart = CACurrentMediaTime()
            
            if self.stutterEventsCounted >= 50 {
                pyroLog("stutter detected!")
            }
            
            self.stutterEventsCounted = 0
        }
        if ns_diff_from_last_req_ts > 1000*1000*40 {
            if (CACurrentMediaTime() - self.lastStutterTime > 0.25 && CACurrentMediaTime() - self.lastStutterTime < 10.0) || ns_diff_from_last_req_ts > 1000*1000*100 {
                self.stutterEventsCounted += 1
                //print(ns_diff_from_last_req_ts, CACurrentMediaTime() - lastStutterTime)
            }
            self.lastStutterTime = CACurrentMediaTime()
        }
        // TODO: adjustable framerate
        // TODO: maybe also call this if we fail to decode for too long.
        if self.lastRequestedTimestamp != 0 && (lagSpiked || self.framesSinceLastDecode > Int(refreshRate*2)) {
            objc_sync_exit(self.frameQueueLock)

            pyroLog("Handle spike! lagSpiked=\(lagSpiked) lastRequestedTimestamp=\(self.lastRequestedTimestamp), timestamp=\(timestamp), framesSinceLastDecode=\(self.framesSinceLastDecode) framesSinceLastIDR=\(self.framesSinceLastIDR) ns_diff_from_last_req_ts=\(ns_diff_from_last_req_ts)")

            // We have to request an IDR to resume the video feed
            
            self.framesSinceLastIDR = 0
            self.framesSinceLastDecode = 0

            retVal = false
            return retVal
        }
        objc_sync_exit(self.frameQueueLock)
        
        self.framesSinceLastDecode = 0
        
        let startedDecodeTime = CACurrentMediaTime()
        
        if currentCodec == ALVR_CODEC_AV1.rawValue && !av1InstantiatedForReal {
            print("Creating AV1 codec for real now.")
            let (attemptVtDecompressionSession, attemptVideoFormat) = VideoHandler.createVideoDecoder(initialNals: nal, codec: currentCodec)
            if attemptVtDecompressionSession != nil && attemptVideoFormat != nil {
                vtDecompressionSession = attemptVtDecompressionSession
                videoFormat = attemptVideoFormat
                av1InstantiatedForReal = true
            }
        }

        // A decoder session that only fails (VideoToolbox can invalidate one, -12903) is never
        // replaced otherwise: the picture then froze for good while packets kept coming (app
        // "hung", 2026-10-15). After 10 failures in a row the session is made anew and an IDR asked.
        let side = max(eye, 0)
        if decoderHealth.withLock({ $0.consecutiveFailures[side] >= 10 }), let videoFormat {
            let lastStatus = decoderHealth.withLock { h in
                defer { h.consecutiveFailures[side] = 0 }
                return h.lastFailure[side]
            }
            pyroLog("Decoder \(eye == 1 ? "right" : eye == 0 ? "left" : "") failed 10 times in a row (last status \(lastStatus)): new decoder session, IDR requested")
            if eye == 1 {
                if let session = vtDecompressionSessionRight { VTDecompressionSessionInvalidate(session) }
                vtDecompressionSessionRight = VideoHandler.makeDecompressionSession(videoFormat: videoFormat)
            } else {
                if let session = vtDecompressionSession { VTDecompressionSessionInvalidate(session) }
                vtDecompressionSession = VideoHandler.makeDecompressionSession(videoFormat: videoFormat)
            }
            return false
        }
        let decodeStatus: (OSStatus) -> Void = { [self] status in
            decoderHealth.withLock { h in
                h.decoded[side] += 1
                if status < 0 {
                    h.failed[side] += 1
                    h.consecutiveFailures[side] += 1
                    h.lastFailure[side] = status
                } else {
                    h.consecutiveFailures[side] = 0
                }
            }
        }
        decoderHealth.withLock { $0.fed[side] += 1 }
        logIfNoNewFrame()

        let frameDecoded: (CVImageBuffer?, CVImageBuffer?) -> Void = { [self] imageBuffer, rightImageBuffer in
            if eye >= 0 {
                receiveDecodedHalf(imageBuffer, eye: eye, timestamp: timestamp, startedDecodeTime: startedDecodeTime, lagNs: ns_diff_from_last_req_ts)
            } else {
                // MV-HEVC: both views at once, drawn as with the eyes encoded separately.
                if let rightImageBuffer {
                    noteMultiviewFrame(imageBuffer, rightImageBuffer)
                }
                queueDecodedFrame(imageBuffer, timestamp: timestamp, startedDecodeTime: startedDecodeTime, lagNs: ns_diff_from_last_req_ts,
                                  rightImageBuffer: rightImageBuffer)
            }
        }

        if eye == 1 {
            // The right half: a second decoder for the same format, made with its first packet.
            if vtDecompressionSessionRight == nil, let videoFormat {
                vtDecompressionSessionRight = VideoHandler.makeDecompressionSession(videoFormat: videoFormat)
            }
            if let session = vtDecompressionSessionRight, let videoFormat {
                VideoHandler.feedVideoIntoDecoder(decompressionSession: session, nals: nal, timestamp: timestamp, videoFormat: videoFormat, codec: currentCodec, status: decodeStatus, callback: frameDecoded)
            }
            return retVal
        }

        if let vtDecompressionSession = self.vtDecompressionSession {
            VideoHandler.feedVideoIntoDecoder(decompressionSession: vtDecompressionSession, nals: nal, timestamp: timestamp, videoFormat: self.videoFormat!, codec: currentCodec, status: decodeStatus, callback: frameDecoded)
        } else {
            // No decoder yet: asking for the decoder config once per frame is enough. PyroWave
            // sends thousands of packets per frame, each of which would otherwise ask again.
            if timestamp == lastForcedResetTimestamp {
                return true
            }
            lastForcedResetTimestamp = timestamp

            let nalViewsPtrDiscarded = UnsafeMutablePointer<AlvrViewParams>.allocate(capacity: 2)
            defer { nalViewsPtrDiscarded.deallocate() }

            alvr_report_frame_decoded(timestamp)
            alvr_report_compositor_start(timestamp, nalViewsPtrDiscarded)
            alvr_report_submit(timestamp, 0)
            
            pyroLog("Force reset decoder")
            
            //return false
            retVal = false
            return retVal
        }
        
        //print("Return from callback")
        
        if self.needsEncoderReset {
            self.needsEncoderReset = false
            //print("Resetting encoder (post)")
            return false
        }
        
        return retVal
    }
    
    // A motion packet of a VideoToolbox stream (network thread, like handleNals). The motion of a
    // frame arrives ahead of it, so the frame before it is the one that began last; a packet that
    // comes after its frame (the streamer had to send the frame first) takes the one before that.
    private func receiveVideoMotion(packet: UnsafeRawBufferPointer, timestamp: UInt64) {
        let settings = ALVRClientApp.gStore.settings
        guard settings.frameInterpolation, settings.useServerMotion, let videoFormat else {
            return
        }
        // The vectors cover the whole frame; with the eyes encoded separately the format is one half.
        var size = CMVideoFormatDescriptionGetDimensions(videoFormat)
        if splitEyes {
            size.width *= 2
        }
        if videoFrameExtrapolation == nil || videoFrameExtrapolationSize.width != size.width || videoFrameExtrapolationSize.height != size.height {
            videoFrameExtrapolationSize = size
            videoFrameExtrapolation = MTLCreateSystemDefaultDevice().flatMap {
                FrameExtrapolation(device: $0, width: Int(size.width), height: Int(size.height))
            }
        }
        let previous = timestamp == lastVideoFrameTimestamp ? previousVideoFrameTimestamp : lastVideoFrameTimestamp
        videoFrameExtrapolation?.receiveServerMotion(packet: packet, timestamp: timestamp, previousFrame: previous)
    }
    private var videoFrameExtrapolationSize = CMVideoDimensions(width: 0, height: 0)

    // One eye's decoded half (VideoToolbox callback threads). The frame goes to the queue once
    // both halves of it are in; a half of an older frame than the one being collected is dropped.
    private func receiveDecodedHalf(_ imageBuffer: CVImageBuffer?, eye: Int, timestamp: UInt64, startedDecodeTime: Double, lagNs: UInt64) {
        guard let imageBuffer else { return }
        let pair: (CVImageBuffer, CVImageBuffer, Double)? = halvesLock.withLock {
            if timestamp < pendingHalves.timestamp {
                return nil
            }
            if timestamp != pendingHalves.timestamp {
                pendingHalves = (timestamp, nil, nil, startedDecodeTime)
            }
            if eye == 0 {
                pendingHalves.left = imageBuffer
                pendingHalves.started = startedDecodeTime
            } else {
                pendingHalves.right = imageBuffer
            }
            guard let left = pendingHalves.left, let right = pendingHalves.right else {
                return nil
            }
            let started = pendingHalves.started
            pendingHalves = (timestamp, nil, nil, 0)
            return (left, right, started)
        }
        if let (left, right, started) = pair {
            queueDecodedFrame(left, timestamp: timestamp, startedDecodeTime: started, lagNs: lagNs, rightImageBuffer: right)
        }
    }
    private let halvesLock = NSLock()

    // MV-HEVC frames are two views like the separately encoded halves (splitEyes: the motion
    // vectors then cover twice the format's width). Logged once per stream with the views' pixel
    // format: the renderer draws two views only from Apple's private formats.
    private var multiviewLogged = false
    private func noteMultiviewFrame(_ left: CVImageBuffer?, _ right: CVImageBuffer) {
        splitEyes = true
        guard !multiviewLogged else { return }
        multiviewLogged = true
        let format = CVPixelBufferGetPixelFormatType(right)
        let name = VideoHandler.coreVideoPixelFormatToStr[format] ?? String(format: "0x%08x", format)
        pyroLog("MV-HEVC: both views decoded, \(CVPixelBufferGetWidth(right))x\(CVPixelBufferGetHeight(right)) \(name), left view \(left != nil ? "in" : "missing")")
    }

    // VideoToolbox decoder health per eye (index 0 also for an undivided frame), for the stall log
    // and the replacement of a failing session in handleNals.
    struct DecoderHealth {
        var fed = [0, 0]
        var decoded = [0, 0]
        var failed = [0, 0]
        var consecutiveFailures = [0, 0]
        var lastFailure: [OSStatus] = [0, 0]
    }
    let decoderHealth = OSAllocatedUnfairLock(initialState: DecoderHealth())
    private var stallLogged = false

    // Network thread, per video packet: once per stall, when packets keep coming but no new frame
    // has been queued for a second, what the decoders and the pairing of the halves are doing.
    private func logIfNoNewFrame() {
        let since = CACurrentMediaTime() - timeLastFrameDecoded
        guard timeLastFrameDecoded > 0, since > 1.0 else {
            stallLogged = false
            return
        }
        guard !stallLogged else { return }
        stallLogged = true
        let h = decoderHealth.withLock { $0 }
        let halves = halvesLock.withLock { pendingHalves }
        let queued = objc_sync_enter(frameQueueLock) == 0 ? frameQueue.count : -1
        objc_sync_exit(frameQueueLock)
        pyroLog(String(format: "No new frame for %.1f s while packets arrive: fed L %ld R %ld, decoded L %ld R %ld, failed L %ld R %ld (in a row L %ld R %ld, last status L %d R %d), halves waiting for %llu (left %@, right %@), newest packet %llu, queue %ld, split %@",
                       since, h.fed[0], h.fed[1], h.decoded[0], h.decoded[1], h.failed[0], h.failed[1],
                       h.consecutiveFailures[0], h.consecutiveFailures[1], h.lastFailure[0], h.lastFailure[1],
                       halves.timestamp, halves.left != nil ? "in" : "missing", halves.right != nil ? "in" : "missing",
                       lastVideoFrameTimestamp, queued, splitEyes ? "yes" : "no"))
    }
    private var pendingHalves: (timestamp: UInt64, left: CVImageBuffer?, right: CVImageBuffer?, started: Double) = (0, nil, nil, 0)

    // Queues a decoded frame for the renderer. Called by the VideoToolbox callback and by the
    // PyroWave decoder, on their own threads. rightImageBuffer: the right eye's half when the eyes
    // are encoded separately (imageBuffer is the left one then).
    func queueDecodedFrame(_ imageBuffer: CVImageBuffer?, timestamp: UInt64, startedDecodeTime: Double, lagNs: UInt64, rightImageBuffer: CVImageBuffer? = nil) {
        guard let imageBuffer = imageBuffer else {
            //print("Frame not decoded")
            return
        }
        if ALVRClientApp.gStore.settings.showPerformanceHud {
            PerformanceTracker.shared.recordDecodeEnd(timestampNs: timestamp)
        }
        //print("Frame decoded")
        
        if (CACurrentMediaTime() - startedDecodeTime > Double(50*MSEC_PER_SEC)) {
            objc_sync_enter(frameQueueLock)

            pyroLog("Handle decode overrun! \(CACurrentMediaTime() - startedDecodeTime) \(framesSinceLastDecode) \(framesSinceLastIDR) \(lagNs)")

            // We have to request an IDR to resume the video feed
            resetEncoding()
            
            framesSinceLastIDR = 0
            framesSinceLastDecode = 0
            objc_sync_exit(frameQueueLock)

            return
        }
        
        timeLastFrameDecoded = CACurrentMediaTime()

        objc_sync_enter(frameQueueLock)
        framesSinceLastDecode = 0
        if frameQueueLastTimestamp != timestamp || true
        {
            alvr_report_frame_decoded(timestamp)
            
            let dummyPose = AlvrPose()
            let viewParamsDummy = [AlvrViewParams(pose: dummyPose, fov: viewFovs[0]), AlvrViewParams(pose: dummyPose, fov: viewFovs[1])]

            // TODO: For some reason, really low frame rates seem to decode the wrong image for a split second?
            // But for whatever reason this is fine at high FPS.
            // From what I've read online, the only way to know if an H264 frame has actually completed is if
            // the next frame is starting, so keep this around for now just in case.
            if frameQueueLastImageBuffer != nil {
                //frameQueue.append(QueuedFrame(imageBuffer: frameQueueLastImageBuffer!, timestamp: frameQueueLastTimestamp))
                frameQueue.append(QueuedFrame(imageBuffer: imageBuffer, timestamp: timestamp, viewParamsValid: false, viewParams: viewParamsDummy, queuedTime: CACurrentMediaTime(), rightImageBuffer: rightImageBuffer))
            }
            else {
                frameQueue.append(QueuedFrame(imageBuffer: imageBuffer, timestamp: timestamp, viewParamsValid: false, viewParams: viewParamsDummy, queuedTime: CACurrentMediaTime(), rightImageBuffer: rightImageBuffer))
            }
            // TODO: make this configurable
            if frameQueue.count > 2 {
                frameQueue.removeFirst()
            }


            frameQueueLastTimestamp = timestamp
            frameQueueLastImageBuffer = imageBuffer
            timeLastFrameSent = CACurrentMediaTime()
        }

        // Pull the very last imageBuffer for a given timestamp
        if frameQueueLastTimestamp == timestamp {
            frameQueueLastImageBuffer = imageBuffer
        }
        var decoded: (frame: QueuedFrame, previous: QueuedFrame?)?
        if let last = frameQueue.last, last.timestamp == timestamp, last.timestamp != lastDecodedFrame?.timestamp {
            decoded = (last, lastDecodedFrame)
            lastDecodedFrame = last
        }

        objc_sync_exit(frameQueueLock)
        if ALVRClientApp.gStore.settings.frameInterpolation && ALVRClientApp.gStore.settings.useServerMotion {
            MotionTimingDiag.shared.note(.frameDecoded, timestamp: timestamp)
        }
        if let decoded {
            frameExtrapolation?.noteDecoded(decoded.frame, previous: decoded.previous)
        }
        //print("End VT callback")
    }
    
    func getHostVersion() -> String {
        var byteArray = [UInt8](repeating: 0, count: 256)

        byteArray.withUnsafeMutableBytes { (ptr: UnsafeMutableRawBufferPointer) -> Void in
            let cStringPtr = ptr.bindMemory(to: CChar.self).baseAddress
            
            alvr_get_server_version(cStringPtr)
        }
        
        if let utf8String = String(bytes: byteArray, encoding: .utf8) {
            let ret = utf8String.trimmingCharacters(in: ["\0"]);
            return ret;
        } else {
            print("Unable to decode alvr_get_server_version into a UTF-8 string.")
            return "failed to decode host version";
        }
    }
    
    // Returns the ALVR hostname in the format "NNNN.client.alvr"
    func getHostname() -> String {
        var byteArray = [UInt8](repeating: 0, count: 256)

        byteArray.withUnsafeMutableBytes { (ptr: UnsafeMutableRawBufferPointer) -> Void in
            let cStringPtr = ptr.bindMemory(to: CChar.self).baseAddress
            
            alvr_hostname(cStringPtr)
        }
        
        if let utf8String = String(bytes: byteArray, encoding: .utf8) {
            let ret = utf8String.trimmingCharacters(in: ["\0"]);
            return ret + ".alvr"; // Hack: runtime needs to fix this D:
        } else {
            print("Unable to decode alvr_hostname into a UTF-8 string.")
            return "unknown.client.alvr";
        }
    }
    
    // Gets the mDNS service name from the client framework, usually "_alvr._tcp"
    func getMdnsService() -> String {
        var byteArray = [UInt8](repeating: 0, count: 256)

        byteArray.withUnsafeMutableBytes { (ptr: UnsafeMutableRawBufferPointer) -> Void in
            let cStringPtr = ptr.bindMemory(to: CChar.self).baseAddress
            
            alvr_mdns_service(cStringPtr)
        }
        
        if let utf8String = String(bytes: byteArray, encoding: .utf8) {
            let ret = utf8String.trimmingCharacters(in: ["\0"]);
            return ret.replacing(".local", with: "", maxReplacements: 1);
        } else {
            print("Unable to decode alvr_mdns_service into a UTF-8 string.")
            return "_alvr._tcp";
        }
    }
    
    // Gets the mDNS protocol ID, used to identify the client version to the Streamer
    // and ensure the protocol versions match.
    func getMdnsProtocolId() -> String {
        var byteArray = [UInt8](repeating: 0, count: 256)

        byteArray.withUnsafeMutableBytes { (ptr: UnsafeMutableRawBufferPointer) -> Void in
            let cStringPtr = ptr.bindMemory(to: CChar.self).baseAddress
            
            alvr_protocol_id(cStringPtr)
        }
        
        if let utf8String = String(bytes: byteArray, encoding: .utf8) {
            let ret = utf8String.trimmingCharacters(in: ["\0"]);
            return ret;
        } else {
            print("Unable to decode alvr_protocol_id into a UTF-8 string.")
            return "unknown";
        }
    }
    
    // Restart the ALVR client framework's event thread if it's unresponsive.
    // "Rescan": drops the connection and searches for the streamer again as after app start; the
    // core opens new announce sockets on the interfaces present now (wired first). Pause/resume is
    // the same path leaving the immersive space takes. The pause has to last until the search loop
    // (0.5 s per round) has seen it, otherwise it keeps its old sockets.
    @Published var rescanning = false

    // True while visionOS runs the display at 100 Hz (flicker compensation) although the app asks
    // for less; shown as a warning next to "Enter". Fed by DisplayRateProbe in the window and by
    // DisplayRateWatch in the immersive space; a period that is neither 90 nor 100 Hz (every
    // display frame or every second one) changes nothing.
    @Published var displayAt100Hz = false

    func updateDisplayRate(period: Double) {
        let near = { (p: Double, tolerance: Double) in abs(period - p) < tolerance }
        let at100 = near(0.010, 0.0007) || near(0.020, 0.0014)
        let at90 = near(1.0 / 90.0, 0.0007) || near(2.0 / 90.0, 0.0014)
        guard at100 || at90 else { return }
        let warn = at100 && refreshRate < 99
        DispatchQueue.main.async {
            if self.displayAt100Hz != warn {
                pyroLog("Display rate warning: \(warn ? "display at 100 Hz" : "display back at 90 Hz")")
                self.displayAt100Hz = warn
            }
        }
    }

    // Where a rescan searches (alvr_set_announce_interfaces): the "Rescan" buttons with the LAN and
    // the Wi-Fi symbol. Until the first rescan the core searches wired first, then Wi-Fi too.
    enum RescanInterfaces: UInt8 {
        case wired = 1
        case wifi = 2
    }

    func rescan(_ interfaces: RescanInterfaces) {
        guard alvrInitialized, !rescanning else { return }
        rescanning = true
        DispatchQueue.global(qos: .userInitiated).async {
            alvr_set_announce_interfaces(interfaces.rawValue)
            pyroLog("Rescan (\(interfaces == .wired ? "LAN only" : "Wi-Fi only")): pausing the client core")
            alvr_pause()
            Thread.sleep(forTimeInterval: 1.0)
            alvr_resume()
            pyroLog("Rescan: resumed, searching for the streamer")
            DispatchQueue.main.async {
                self.rescanning = false
            }
        }
    }

    func kickAlvr() {
        stop()
        alvrInitialized = false
        alvr_destroy()
        initializeAlvr()
        
        timeLastAlvrEvent = CACurrentMediaTime()
        timeLastFrameGot = CACurrentMediaTime()
        timeLastFrameSent = CACurrentMediaTime()
        
        clearHostVersion()
    }

    // The main event thread
    func handleAlvrEvents() {
        print("Start event thread...")
        Thread.setThreadPriority(0.9)
        currentCodec = -1
        av1InstantiatedForReal = false
        while inputRunning {
            eventHeartbeat += 1
            // Send periodic updated values, such as battery percentage, once every five seconds
            let currentTime = CACurrentMediaTime()
            if currentTime - timeLastSentPeriodicUpdatedValues >= 15.0 {
                handlePeriodicUpdatedValues()
            }
            if (currentTime - timeLastSentMdnsBroadcast >= 2.1 && self.mdnsListenerRegistered) || (currentTime - timeLastSentMdnsBroadcast >= 5.1) {
                handleMdnsBroadcasts()
            }
            
            if currentTime - timeLastCheckedBackgrounded >= 0.1 {
                timeLastCheckedBackgrounded = CACurrentMediaTime()
                DispatchQueue.main.async {
                    let state = UIApplication.shared.applicationState
                    if state == .background {
                        print("App in background, exiting")
                        if let service = self.mdnsListener {
                            service.cancel()
                            self.mdnsListener = nil
                        }
                        // Stops the lizard-mode keepalive. This works precisely
                        // because it is the *absence* of traffic and not a
                        // write: nothing has to reach the controller before
                        // exit(0) kills us, and the controller's own watchdog
                        // restores lizard mode a few seconds later.
                        SteamControllerManager.shared.stopAll()
                        exit(0)
                    }
                }
                
                if !renderStarted && streamingActive {
                    WorldTracker.shared.sendFakeTracking(viewFovs: viewFovs, targetTimestamp: CACurrentMediaTime() - 1.0)
                }
            }
            
            let diffSinceLastEvent = 0.0//currentTime - timeLastAlvrEvent
            let diffSinceLastNal = currentTime - timeLastFrameGot
            let diffSinceLastDecode = currentTime - timeLastFrameSent
            /*if (!renderStarted && timeLastAlvrEvent != 0 && timeLastFrameGot != 0 && (diffSinceLastEvent >= 20.0 || diffSinceLastNal >= 20.0))
               || (renderStarted && timeLastAlvrEvent != 0 && timeLastFrameGot != 0 && (diffSinceLastEvent >= 30.0 || diffSinceLastNal >= 30.0))
               || (renderStarted && timeLastFrameSent != 0 && (diffSinceLastDecode >= 30.0)) {
                EventHandler.shared.updateConnectionState(.disconnected)
                
                pyroLog("Kick ALVR...")
                pyroLog("diffSinceLastEvent: \(diffSinceLastEvent)")
                pyroLog("diffSinceLastNal: \(diffSinceLastNal)")
                pyroLog("diffSinceLastDecode: \(diffSinceLastDecode)")
                kickAlvr()
            }*/
            
            if (!renderStarted && timeLastAlvrEvent != 0 && timeLastFrameGot != 0 && (diffSinceLastEvent >= 20.0 || diffSinceLastNal >= 20.0))
               || (renderStarted && timeLastAlvrEvent != 0 && timeLastFrameGot != 0 && (diffSinceLastEvent >= 30.0 || diffSinceLastNal >= 30.0))
               || (renderStarted && timeLastFrameSent != 0 && (diffSinceLastDecode >= 30.0)) {
                EventHandler.shared.updateConnectionState(.disconnected)
                
                pyroLog("Kick ALVR...")
                pyroLog("diffSinceLastEvent: \(diffSinceLastEvent)")
                pyroLog("diffSinceLastNal: \(diffSinceLastNal)")
                pyroLog("diffSinceLastDecode: \(diffSinceLastDecode)")
                
                alvr_report_fatal_decoder_error("Gimme frames >:(")
                
                timeLastAlvrEvent = CACurrentMediaTime()
                timeLastFrameGot = CACurrentMediaTime()
                timeLastFrameSent = CACurrentMediaTime()
            }
            
            if alvrInitialized && (diffSinceLastNal >= 5.0) {
                pyroLog("Request IDR")
                resetEncoding()
                timeLastFrameGot = CACurrentMediaTime()
            }

            var alvrEvent = AlvrEvent()
            let res = alvr_poll_event(&alvrEvent)
            if !res {
                Thread.sleep(forTimeInterval: 0.001)
                continue
            }
            timeLastAlvrEvent = CACurrentMediaTime()
            switch UInt32(alvrEvent.tag) {
            case ALVR_EVENT_HUD_MESSAGE_UPDATED.rawValue:
                print("hud message updated")
                if !renderStarted {
                    let hudMessageBuffer = UnsafeMutableBufferPointer<CChar>.allocate(capacity: 1024)
                    alvr_hud_message(hudMessageBuffer.baseAddress)
                    let message = String(cString: hudMessageBuffer.baseAddress!, encoding: .utf8)!
                    if message.starts(with: "The streamer is restarting") {
                        if streamingActive {
                            streamingActive = false
                            stop()
                            timeLastAlvrEvent = CACurrentMediaTime()
                            timeLastFrameSent = CACurrentMediaTime()
                            currentCodec = -1
                        }
                    }
                    parseMessage(message)
                    print(message)
                    hudMessageBuffer.deallocate()
                }
                Settings.clearSettingsCache()
                updateHostVersion()
            case ALVR_EVENT_STREAMING_STARTED.rawValue:
                pyroLog("streaming started \(alvrEvent.STREAMING_STARTED)")
                updateHostVersion()
                numberOfEventThreadRestarts = 0
                
                encodingGamma = alvrEvent.STREAMING_STARTED.encoding_gamma
                enableHdr = alvrEvent.STREAMING_STARTED.enable_hdr
                if !streamingActive {
                    streamEvent = alvrEvent
                    streamingActive = true
                    resetEncoding()
                    framesSinceLastIDR = 0
                    framesSinceLastDecode = 0
                    lastIpd = -1
                    currentCodec = -1
                    EventHandler.shared.updateConnectionState(.connected)
                }
                if !renderStarted {
                    WorldTracker.shared.sendFakeTracking(viewFovs: viewFovs, targetTimestamp: CACurrentMediaTime() - 1.0)
                }
                Settings.clearSettingsCache()
            case ALVR_EVENT_STREAMING_STOPPED.rawValue:
                pyroLog("streaming stopped")
                if streamingActive {
                    streamingActive = false
                    stop()
                    timeLastAlvrEvent = CACurrentMediaTime()
                    timeLastFrameSent = CACurrentMediaTime()
                    currentCodec = -1
                }
                Settings.clearSettingsCache()
                clearHostVersion()
            case ALVR_EVENT_HAPTICS.rawValue:
                //print("haptics: \(alvrEvent.HAPTICS)")
                let haptics = alvrEvent.HAPTICS
                var duration = Double(haptics.duration_s)
                
                // Hack: Controllers can't do 10ms vibrations.
                if duration < 0.032 {
                    duration = 0.032
                }
                if haptics.device_id == WorldTracker.deviceIdLeftHand {
                    WorldTracker.shared.leftHapticsStart = CACurrentMediaTime()
                    WorldTracker.shared.leftHapticsEnd = CACurrentMediaTime() + duration
                    WorldTracker.shared.leftHapticsFreq = haptics.frequency
                    WorldTracker.shared.leftHapticsAmplitude = haptics.amplitude
                }
                else {
                    WorldTracker.shared.rightHapticsStart = CACurrentMediaTime()
                    WorldTracker.shared.rightHapticsEnd = CACurrentMediaTime() + duration
                    WorldTracker.shared.rightHapticsFreq = haptics.frequency
                    WorldTracker.shared.rightHapticsAmplitude = haptics.amplitude
                }
            case ALVR_EVENT_DECODER_CONFIG.rawValue:
                streamingActive = true
                currentCodec = Int(alvrEvent.DECODER_CONFIG.codec)
                pyroLog("create decoder \(alvrEvent.DECODER_CONFIG) codec ID: \(currentCodec)")
                Settings.clearSettingsCache()
                updateHostVersion()

                if currentCodec == ALVR_CODEC_PYRO_WAVE.rawValue {
                    // The decoder config is the streamer's PyroWaveStreamConfig: frame size and
                    // chroma layout. Like the VideoToolbox session, the decoder is created once
                    // per stream.
                    if pyroWaveDecoder == nil {
                        let numBytes = alvr_get_decoder_config(nil)
                        let configBuffer = UnsafeMutableBufferPointer<UInt8>.allocate(capacity: max(Int(numBytes), 1))
                        defer { configBuffer.deallocate() }
                        if numBytes > 0 {
                            alvr_get_decoder_config(configBuffer.baseAddress)
                        }
                        let configBytes = UnsafeBufferPointer(start: configBuffer.baseAddress, count: Int(numBytes))
                        pyroWaveDecoder = PyroWaveDecoder(configBytes: configBytes) { [weak self] pixelBuffer, timestamp, startedDecodeTime in
                            self?.queueDecodedFrame(pixelBuffer, timestamp: timestamp, startedDecodeTime: startedDecodeTime, lagNs: 0)
                        }
                        videoFormat = pyroWaveDecoder?.formatDescription
                        if pyroWaveDecoder == nil {
                            pyroLog("PyroWave decoder could not be created, frames will be dropped")
                        }
                        // As createVideoDecoder does for VideoToolbox: ask visionOS for the stream's
                        // rate. Without it the display rate was left to visionOS, which switched to
                        // 100 Hz under a 90 fps stream mid-session (every tenth display frame then had
                        // no new video frame). "Default" means the rate the streamer runs at here,
                        // not defaultRefreshRate (120 Hz on devices with AV1 decoding).
                        let hint = streamEvent?.STREAMING_STARTED.refresh_rate_hint ?? 0
                        VideoHandler.applyRefreshRate(videoFormat: videoFormat, streamRateForDefault: hint > 0 ? hint : nil)
                    }
                }
                // Don't reinstantiate the decoder if it's already created.
                else if vtDecompressionSession == nil {
                    let numBytes = alvr_get_decoder_config(nil)
                    var nalBuffer: UnsafeMutableBufferPointer<UInt8>? = nil
                    if numBytes > 0 {
                        nalBuffer = UnsafeMutableBufferPointer<UInt8>.allocate(capacity: Int(numBytes))
                    }
                    else {
                        nalBuffer = UnsafeMutableBufferPointer<UInt8>.allocate(capacity: Int(1))
                    }
                    defer { nalBuffer?.deallocate() }
                    alvr_get_decoder_config(nalBuffer?.baseAddress)

                    av1InstantiatedForReal = false
                    (vtDecompressionSession, videoFormat) = VideoHandler.createVideoDecoder(initialNals: nalBuffer!, codec: currentCodec)
                }

                EventHandler.shared.updateConnectionState(.connected)
                //WorldTracker.shared.needsRecenterTrigger = true
             case ALVR_EVENT_REAL_TIME_CONFIG.rawValue:
                print("TODO real-time config")
             default:
                 print("unknown msg")
             }
             Thread.sleep(forTimeInterval: 0.0001)
        }
        
        print("Events thread stopped")
    }
    
    func updateConnectionState(_ newState: ConnectionState) {
        if renderStarted || self.connectionState == newState {
            return
        }
        DispatchQueue.main.async {
            self.connectionState = newState
        }
    }

    func parseMessage(_ message: String) {
        var flavorText = ""
        let lines = message.components(separatedBy: "\n")
        for line in lines {
            if line == "" {
                continue
            }
            if line.starts(with: "ALVR") {
                let split = line.split(separator: " ")
                if split.count == 2 {
                    updateVersion(split[1].trimmingCharacters(in: .whitespaces))
                    continue
                }
            }
            let keyValuePair = line.split(separator: ":")
            if keyValuePair.count == 2 {
                let key = keyValuePair[0].trimmingCharacters(in: .whitespaces)
                let value = keyValuePair[1].trimmingCharacters(in: .whitespaces)
                
                if key == "hostname" {
                    updateHostname(getHostname())
                } else if key == "IP" {
                    updateIP(value)
                }
            }
            else {
                flavorText += line + "\n"
            }
        }
        
        if flavorText == "The stream will begin soon\nPlease wait...\n" {
            flavorText = "The stream is ready."
        }
        
        DispatchQueue.main.async {
            self.connectionFlavorText = flavorText
        }
    }

    func updateHostname(_ newHostname: String) {
        DispatchQueue.main.async {
            self.hostname = newHostname
        }
    }

    func updateIP(_ newIP: String) {
        DispatchQueue.main.async {
            self.IP = newIP
        }
    }

    func updateVersion(_ newVersion: String) {
        DispatchQueue.main.async {
            self.alvrVersion = newVersion
        }
    }
    
    func updateHostVersion() {
        DispatchQueue.main.async {
            self.hostAlvrVersion = self.getHostVersion()
            let majorMinorRev = self.hostAlvrVersion.split(separator: ".")
            if majorMinorRev.count >= 3 {
                self.hostAlvrMajor = Int(majorMinorRev[0]) ?? 20
                self.hostAlvrMinor = Int(majorMinorRev[1]) ?? 11
                self.hostAlvrRevision = Int(majorMinorRev[2]) ?? 0
                pyroLog("Host version: v\(self.hostAlvrMajor).\(self.hostAlvrMinor).\(self.hostAlvrRevision), raw: \(self.hostAlvrVersion)")
            }
        }
    }
    
    func clearHostVersion() {
        DispatchQueue.main.async {
            self.hostAlvrVersion = ""
        }
    }

    func isHostVersionAtLeast(_ major: Int, _ minor: Int, _ revision: Int) -> Bool {
        if hostAlvrMajor != major { return hostAlvrMajor > major }
        if hostAlvrMinor != minor { return hostAlvrMinor > minor }
        return hostAlvrRevision >= revision
    }
}

enum ConnectionState {
    case connected, disconnected, connecting
}

struct QueuedFrame {
    let imageBuffer: CVImageBuffer
    let timestamp: UInt64
    let viewParamsValid: Bool
    let viewParams: [AlvrViewParams]
    // CACurrentMediaTime() when the decoded frame was queued (0 if unknown), for the renderer's
    // frame buffering measurement (TrackingSendPhase).
    var queuedTime: Double = 0
    // The right eye's half, when the streamer encodes the eyes separately (imageBuffer is the
    // left one then).
    var rightImageBuffer: CVImageBuffer? = nil
}
