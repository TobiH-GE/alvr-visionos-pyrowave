/*
Abstract:
The Entry content for a volume.
*/

import SwiftUI
import UIKit

struct Entry: View {
    @ObservedObject var eventHandler = EventHandler.shared
    @EnvironmentObject var gStore: GlobalSettingsStore
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.self) var environment
    @Environment(\.openWindow) private var openWindow
    let saveAction: ()->Void
    
    let refreshRatesPost20 = ["Default", "90", "96", "100", "120"]
    let refreshRatesPre20 = ["Default", "90", "96"]
    
    let chromaFormatter: NumberFormatter = {
        let formatter = NumberFormatter()
        formatter.numberStyle = .decimal
        return formatter
    }()
    
    @State private var chromaRangeMaximum: Float = 1.0

    // Derived from gStore so the swatch always reflects the persisted color.
    // A separate @State copy silently drifts if nothing syncs it (see git history).
    private var chromaKeyColor: Binding<Color> {
        Binding(
            get: {
                Color(.sRGB,
                      red: Double(gStore.settings.chromaKeyColorR),
                      green: Double(gStore.settings.chromaKeyColorG),
                      blue: Double(gStore.settings.chromaKeyColorB))
            },
            set: { newValue in
                let resolved = newValue.resolve(in: environment)
                gStore.settings.chromaKeyColorR = min(max(resolved.red, 0.0), 1.0)
                gStore.settings.chromaKeyColorG = min(max(resolved.green, 0.0), 1.0)
                gStore.settings.chromaKeyColorB = min(max(resolved.blue, 0.0), 1.0)
                saveAction()
            }
        )
    }
    func applyRangeSettings() {
        if gStore.settings.chromaKeyDistRangeMax < 0.001 {
            gStore.settings.chromaKeyDistRangeMax = 0.001
        }
        if gStore.settings.chromaKeyDistRangeMax > 1.0 {
            gStore.settings.chromaKeyDistRangeMax = 1.0
        }
        if gStore.settings.chromaKeyDistRangeMin < 0.0 {
            gStore.settings.chromaKeyDistRangeMin = 0.0
        }
        if gStore.settings.chromaKeyDistRangeMin > 1.0 {
            gStore.settings.chromaKeyDistRangeMin = 1.0
        }
        
        if gStore.settings.chromaKeyDistRangeMin > gStore.settings.chromaKeyDistRangeMax {
            gStore.settings.chromaKeyDistRangeMin = gStore.settings.chromaKeyDistRangeMax - 0.001
        }
        chromaRangeMaximum = gStore.settings.chromaKeyDistRangeMax
        saveAction()
    }
    
    func applyStreamHz() {
        VideoHandler.applyRefreshRate(videoFormat: EventHandler.shared.videoFormat)
    }

    var body: some View {
        VStack {
            VStack {
                Image(.alvrCombinedLogoHqLight)
                .resizable()
                .aspectRatio(contentMode: .fit)
                .accessibilityLabel("ALVR logo")
                .frame(maxWidth: .infinity, maxHeight: 150)
                .padding(.top)
                
                if eventHandler.alvrVersion != "" {
                    Text(eventHandler.alvrVersion)
                        .font(.system(size: 20, weight: .bold))
                }
                else {
                    Text("Loading settings...")
                        .font(.system(size: 20, weight: .bold))
                }
                
                VStack {
                    Text(eventHandler.connectionFlavorText)
                        .font(.system(size: 15))
                }
                .frame( maxWidth: .infinity, minHeight: 50, maxHeight: 50, alignment: .top)
            }
            .frame(minHeight: 200)
            
            TabView {
                VStack {
                    Text("Main Settings:")
                        .font(.system(size: 20, weight: .bold))
                    Toggle(isOn: $gStore.settings.showHandsOverlaid) {
                        Text("Show hands overlaid")
                    }
                    .toggleStyle(.switch)
                    
                    Toggle(isOn: $gStore.settings.disablePersistentSystemOverlays) {
                        Text("Disable persistent system overlays (palm gesture)")
                    }
                    .toggleStyle(.switch)
                  
                    Toggle(isOn: $gStore.settings.keepSteamVRCenter) {
                        Text("Crown Button long-press ignored by SteamVR")
                    }
                    .toggleStyle(.switch)
                    
                    Toggle(isOn: $gStore.settings.enableDoubleTapForHands) {
                        Text("Clack controllers together twice while looking at them to switch to hand tracking")
                    }
                    .toggleStyle(.switch)
                    
                    Toggle(isOn: $gStore.settings.emulatedPinchInteractions) {
                        Text("Send gaze-pinch interactions as controller inputs")
                    }
                    .toggleStyle(.switch)
                    
                    Toggle(isOn: $gStore.settings.claimControllerHomeButton) {
                        Text("Send the controller PS/Home button to games")
                    }
                    .toggleStyle(.switch)
                    if gStore.settings.claimControllerHomeButton {
                        ControllerHomeButtonHint()
                    }
                    
                    HStack {
                        Text("Stream refresh rate*")
                        Picker("Stream refresh rate", selection: $gStore.settings.streamFPS) {
                            if #unavailable(visionOS 2.0) {
                                ForEach(refreshRatesPre20, id: \.self) {
                                    Text($0)
                                }
                            }
                            else {
                                ForEach(refreshRatesPost20, id: \.self) {
                                    Text($0)
                                }
                            }
                        }
                        .pickerStyle(.menu)
                        .onChange(of: gStore.settings.streamFPS) {
                            applyStreamHz()
                        }
                        .frame(maxWidth: .infinity, alignment: .trailing)
                    }
                    if #unavailable(visionOS 2.0) {
                        Text("*Higher refresh rates cause skipping when displaying 30P content, or judder while passthrough is active")
                            .font(.system(size: 10))
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    else {
                        Text("*Higher refresh rates cause skipping when displaying 30P content")
                            .font(.system(size: 10))
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                .frame(minWidth: 450)
                .padding()
                .tabItem {
                    Label("Main Settings", systemImage: "network")
                }

                ScrollView {
                    VStack {
                        Text("Advanced Settings:")
                            .font(.system(size: 20, weight: .bold))
                    
                        Toggle(isOn: $gStore.settings.realityKitRenderer) {
                            Text("RealityKit renderer*")
                            Text("*Deprecated! May cause juddering and/or nausea!")
                            .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                    
                        Toggle(isOn: $gStore.settings.chromaKeyEnabled) {
#if XCODE_BETA_16
                            if #unavailable(visionOS 2.0) {
                                Text("Enable Chroma Keyed Passthrough*")
                                Text("*Only works with RealityKit renderer")
                                .font(.system(size: 10))
                            }
                            else {
                                Text("Enable Chroma Keyed Passthrough")
                            }
#else
                            Text("Enable Chroma Keyed Passthrough*")
                            Text("*Only works with RealityKit renderer")
                            .font(.system(size: 10))
#endif
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.chromaKeyEnabled) {
                            saveAction()
                        }
                    
                        ColorPicker("Chroma Key Color", selection: chromaKeyColor)
                        
                        Text("Chroma Blend Distance Min/Max").frame(maxWidth: .infinity, alignment: .leading)
                        HStack {
                           Slider(value: $gStore.settings.chromaKeyDistRangeMin,
                                  in: 0...chromaRangeMaximum,
                                  step: 0.01) {
                               Text("Chroma Blend Distance Min")
                           }
                           .onChange(of: gStore.settings.chromaKeyDistRangeMin) {
                               applyRangeSettings()
                           }
                           TextField("Chroma Blend Distance Min", value: $gStore.settings.chromaKeyDistRangeMin, formatter: chromaFormatter)
                           .textFieldStyle(RoundedBorderTextFieldStyle())
                           .onChange(of: gStore.settings.chromaKeyDistRangeMin) {
                               applyRangeSettings()
                           }
                           .frame(width: 100)
                        }
                        HStack {
                           Slider(value: $gStore.settings.chromaKeyDistRangeMax,
                                  in: 0.001...1,
                                  step: 0.01) {
                               Text("Chroma Blend Distance Max")
                           }
                           .onChange(of: gStore.settings.chromaKeyDistRangeMax) {
                               applyRangeSettings()
                           }
                           TextField("Chroma Blend Distance Max", value: $gStore.settings.chromaKeyDistRangeMax, formatter: chromaFormatter)
                           .textFieldStyle(RoundedBorderTextFieldStyle())
                           .onChange(of: gStore.settings.chromaKeyDistRangeMax) {
                               applyRangeSettings()
                           }
                           .frame(width: 100)
                        }
#if IS_ALVR_TESTFLIGHT
                       Toggle(isOn: $gStore.settings.forceMipmapEyeTracking) {
                            Text("Force visionOS 1.x eye tracking")
                            Text("*Eye tracking requires Experimental Renderer. Moves faster, but requires obstructing the left eye FoV.")
                                .font(.system(size: 10))
                            Text("Long click View Recording in the Control Center to select ALVR broadcaster.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
#endif
                        Toggle(isOn: $gStore.settings.enablePersonaFaceTracking) {
                            Text("Use Spatial Persona for Face Tracking (Beta)")
                            Text("*Currently requires RealityKit renderer")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        
                        Toggle(isOn: $gStore.settings.showFaceTrackingDebug) {
                            Text("Show Face Tracking Debug View (Beta)")
                            Text("*Currently requires RealityKit renderer")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        
                        Toggle(isOn: $gStore.settings.enableProgressive) {
                            Text("Enable progressive mode (use Digital Crown)")
                            Text("*Currently requires RealityKit renderer")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        
                        Toggle(isOn: $gStore.settings.dismissWindowOnEnter) {
                            Text("Dismiss this window on entry")
                        }
                        .toggleStyle(.switch)
                        
                        Text("FoV Scale").frame(maxWidth: .infinity, alignment: .leading)
                        HStack {
                           Slider(value: $gStore.settings.fovRenderScale,
                                  in: 0.2...1.6,
                                  step: 0.1) {
                               Text("FoV Scale")
                           }
                           .onChange(of: gStore.settings.fovRenderScale) {
                               applyRangeSettings()
                           }
                           TextField("FoV Scale", value: $gStore.settings.fovRenderScale, formatter: chromaFormatter)
                           .textFieldStyle(RoundedBorderTextFieldStyle())
                           .onChange(of: gStore.settings.fovRenderScale) {
                               applyRangeSettings()
                           }
                           .frame(width: 100)
                        }
                        Text("Increase FoV for timewarp comfort, or sacrifice FoV for sharpness")
                            .font(.system(size: 10))
                            .frame(maxWidth: .infinity, alignment: .leading)

                        Toggle(isOn: $gStore.settings.targetHandsAtRoundtripLatency) {
                            Text("Target hand prediction at round-trip latency (may cause jittering)")
                        }
                        .toggleStyle(.switch)

                        Toggle(isOn: Binding(
                            get: { gStore.settings.chaperoneDistanceCm > 0 },
                            set: { isOn in
                                gStore.settings.chaperoneDistanceCm = isOn ? 30 : 0
                                saveAction()
                            }
                        )) {
                            Text("Proximity Chaperone")
                            Text("Highlights nearby objects when you get too close.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)

                        if gStore.settings.chaperoneDistanceCm > 0 {
                            Text("Chaperone Distance").frame(maxWidth: .infinity, alignment: .leading)
                            HStack {
                               Slider(value: Binding(
                                   get: { Double(gStore.settings.chaperoneDistanceCm) },
                                   set: { newValue in
                                       let rounded = Int(newValue.rounded())
                                       // Snap invalid values: if between 1-29, snap to 30
                                       if rounded > 0 && rounded < 30 {
                                           gStore.settings.chaperoneDistanceCm = 30
                                       } else {
                                           gStore.settings.chaperoneDistanceCm = rounded
                                       }
                                   }
                               ),
                               in: 30...60,
                               step: 5) {
                                   Text("Chaperone Distance")
                               }
                               .onChange(of: gStore.settings.chaperoneDistanceCm) {
                                   saveAction()
                               }

                               Text("\(gStore.settings.chaperoneDistanceCm) cm")
                                   .frame(width: 60, alignment: .trailing)
                                   .foregroundColor(.secondary)
                            }
                        }
                        
                        Toggle(isOn: $gStore.settings.showPerformanceHud) {
                            Text("Performance HUD")
                            Text("Shows a performance panel anchored to your left forearm.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.showPerformanceHud) {
                            saveAction()
                        }

                        Toggle(isOn: $gStore.settings.singleFrameBuffer) {
                            Text("Single Frame Buffer")
                            Text("Always shows the newest decoded frame instead of keeping one queued. Up to one frame less latency; may judder if frames arrive unevenly.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.singleFrameBuffer) {
                            saveAction()
                        }

                        Toggle(isOn: $gStore.settings.lateFramePickup) {
                            Text("Late Frame Pickup")
                            Text("Picks the video frame just before the rendering deadline instead of early, so a fresher frame is shown. Metal renderer only.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.lateFramePickup) {
                            saveAction()
                        }

                        Toggle(isOn: $gStore.settings.trackingSendPhase) {
                            Text("Tracking Send Phase")
                            Text("Sends the head pose as late in the display cycle as the stream allows, so each frame is rendered from a fresher pose and waits less before it is shown. Self-adjusting. Metal renderer only; needs the streamer's \"Phase-lock frame pacing to headset\".")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.trackingSendPhase) {
                            saveAction()
                        }

                        Toggle(isOn: $gStore.settings.smoothHeadPrediction) {
                            Text("Smooth Head Prediction")
                            Text("Filters the head's rotation and movement speed before the pose is predicted ahead for the streamer: strongly while the head is still or slow, hardly during fast turns. Removes the jitter of the predicted pose that makes view-fixed content (HUD, menus) and the in-between frames restless.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.smoothHeadPrediction) {
                            saveAction()
                        }

                        Toggle(isOn: $gStore.settings.frameInterpolation) {
                            Text("Frame Interpolation")
                            Text("When the stream runs slower than the display (45 fps at 90 Hz, 50 fps at 100 Hz), every second display shows an in-between frame, made once the next frame has arrived from the motion between the two: one display period (~11 ms) more latency for motion in the scene, head turns stay as fast as before. PyroWave, and HEVC, H.264 or AV1 with the streamer's motion vectors (NVENC); Metal renderer only.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.frameInterpolation) {
                            saveAction()
                        }

                        Toggle(isOn: $gStore.settings.useServerMotion) {
                            Text("Interpolation: Use Server Motion Vectors")
                            Text("Takes the motion from the vectors the streamer sends (its setting \"Send motion vectors\", NVIDIA Optical Flow on the original frames). Off: the motion is estimated on the headset's GPU from the PyroWave picture (PyroWave only; HEVC, H.264 and AV1 always need the streamer's vectors).")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.useServerMotion) {
                            saveAction()
                        }

                        Toggle(isOn: $gStore.settings.frameInterpolationPredict) {
                            Text("Interpolation: Predict with Streamer Vectors")
                            Text("Shows each new frame at once, without the display period of extra latency, and its repeat as the frame moved forward along the motion to the next frame, which the streamer's vectors bring before that frame arrives (about 6 ms ahead with HEVC, 3-4 ms with PyroWave). Areas that only the next frame shows cannot be filled. Needs Use Server Motion Vectors.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.frameInterpolationPredict) {
                            saveAction()
                        }

                        Toggle(isOn: $gStore.settings.frameInterpolationBlend) {
                            Text("Interpolation: Blend Both Frames")
                            Text("Builds the in-between from both frames, keeps still areas such as text exactly as decoded, and fades to a plain mix where the motion does not fit. Off: only the newer frame is moved, which costs far less GPU time at high resolutions.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.frameInterpolationBlend) {
                            saveAction()
                        }

                        Toggle(isOn: $gStore.settings.frameInterpolationStreamerChoice) {
                            Text("Interpolation: Motion Choice from Streamer")
                            Text("The streamer chooses, on the original frames, every 8x8 pixels between the motion vectors, head rotation only and no motion (HUD), and sends the choice with the vectors (its setting \"Send motion choice\"): the same as Choose Motion per Pixel, at no GPU cost here. Needs Use Server Motion Vectors; for frames without it, Choose Motion per Pixel applies if on.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.frameInterpolationStreamerChoice) {
                            saveAction()
                        }

                        Toggle(isOn: $gStore.settings.frameInterpolationFillCovered) {
                            Text("Interpolation: Fill Covered Areas from the Previous Frame")
                            Text("Without Blend Both Frames: where an object moved over the background (a railing post passing a far city), the newer frame does not show what the in-between does there, and the post's leading edge tore. The previous frame fills it in. Costs one extra lookup of the motion field per pixel.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.frameInterpolationFillCovered) {
                            saveAction()
                        }

                        HStack {
                            Text("Late Frames: Carry Motion Forward")
                            Slider(value: $gStore.settings.frameInterpolationMaxLate, in: 0.5...2.0, step: 0.25) {
                                Text("Late Frames: Carry Motion Forward")
                            }
                            .onChange(of: gStore.settings.frameInterpolationMaxLate) {
                                saveAction()
                            }
                            Text(String(format: "%.2f", gStore.settings.frameInterpolationMaxLate))
                                .frame(width: 50)
                        }
                        Text("How far, in frames, the picture keeps moving along its motion while the next frame is late. 0.5 (default): frames a few milliseconds late. 1 to 1.5: also a frame the game did not deliver at all, which otherwise shows as a short stop and a jump; the more, the more motion is guessed (edges where something is uncovered can warp briefly). Frames on time are not affected.")
                            .font(.system(size: 10))

                        HStack {
                            Text("Interpolation Buffer")
                            Slider(value: $gStore.settings.frameInterpolationBuffer, in: -1...15, step: 1) {
                                Text("Interpolation Buffer")
                            }
                            .onChange(of: gStore.settings.frameInterpolationBuffer) {
                                saveAction()
                            }
                            Text(gStore.settings.frameInterpolationBuffer < 0 ? "Auto"
                                 : (gStore.settings.frameInterpolationBuffer == 0 ? "Off" : String(format: "%.0f ms", gStore.settings.frameInterpolationBuffer)))
                                .frame(width: 60)
                        }
                        Text("Interpolation (not Predict): the picture runs this much later, so a frame that arrives a little late still gets its in-betweens instead of the previous one being carried forward (jerks on pans, more often with 3x). Off (default). Auto: as much as the last frames needed, up to 12 ms, usually 0 when frames arrive on time. Costs that much extra delay of the content; head turns are not delayed. The value in use is in the log every 5 s.")
                            .font(.system(size: 10))

                        Toggle(isOn: $gStore.settings.frameInterpolationSelect) {
                            Text("Interpolation: Choose Motion per Pixel")
                            Text("Once per new frame, every 8x8 pixels take whichever motion makes the two frames agree best on their PyroWave lowpass band (the motion field, head rotation only, none for HUD elements fixed to the view, optionally the neighbour cells' motion), on the headset's GPU. Fixes doubled and torn HUD text.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.frameInterpolationSelect) {
                            saveAction()
                        }
                        if gStore.settings.frameInterpolationSelect {
                            HStack {
                                Text("Candidates")
                                Slider(value: $gStore.settings.frameInterpolationSelectCandidates, in: 3...7, step: 1) {
                                    Text("Motion Choice Candidates")
                                }
                                .onChange(of: gStore.settings.frameInterpolationSelectCandidates) {
                                    saveAction()
                                }
                                Text(String(format: "%.0f", gStore.settings.frameInterpolationSelectCandidates))
                                    .frame(width: 50)
                            }
                            HStack {
                                Text("Samples")
                                Slider(value: $gStore.settings.frameInterpolationSelectGrid, in: 2...3, step: 1) {
                                    Text("Motion Choice Samples")
                                }
                                .onChange(of: gStore.settings.frameInterpolationSelectGrid) {
                                    saveAction()
                                }
                                Text(gStore.settings.frameInterpolationSelectGrid >= 2.5 ? "3x3" : "2x2")
                                    .frame(width: 50)
                            }
                            Text("3 candidates and 2x2 samples cost about a fifth of 7 and 3x3 in GPU time.")
                                .font(.system(size: 10))
                        }

                        Toggle(isOn: $gStore.settings.maxRenderQuality) {
                            Text("Max Render Quality")
                            Text("Renders at visionOS's maximum render quality (6262x5020 per eye instead of 4338x3478), so a sharper stream center is shown as sent. Match the streamer's resolution (e.g. 6240x4992) to use it. Costs GPU time on the headset. Metal renderer, visionOS 26; takes effect the next time the stream opens.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.maxRenderQuality) {
                            saveAction()
                        }

                        HStack {
                            VStack(alignment: .leading) {
                                Text("Video Filter")
                                Text("How the video is scaled onto the display. Bicubic keeps edges crisper than bilinear; FSR (AMD FidelityFX Super Resolution 1) follows edge directions and suits the ~1.5x upscale of the stream center best. Slightly more GPU work on the headset. Metal renderer; applies within a second while streaming.")
                                    .font(.system(size: 10))
                            }
                            Picker("Video Filter", selection: $gStore.settings.videoFilter) {
                                ForEach(["Bilinear", "Bicubic", "FSR"], id: \.self) {
                                    Text($0)
                                }
                            }
                            .pickerStyle(.menu)
                            .onChange(of: gStore.settings.videoFilter) {
                                saveAction()
                            }
                        }

                        Toggle(isOn: $gStore.settings.sharpenEnabled) {
                            Text("Sharpen")
                            Text("Contrast adaptive sharpening of the video, to offset the softening at low bits per pixel. Too strong amplifies compression noise and can shimmer with head motion. Metal renderer; applies within a second while streaming.")
                                .font(.system(size: 10))
                        }
                        .toggleStyle(.switch)
                        .onChange(of: gStore.settings.sharpenEnabled) {
                            saveAction()
                        }
                        if gStore.settings.sharpenEnabled {
                            HStack {
                                Text("Strength")
                                Slider(value: $gStore.settings.sharpenStrength, in: 0...1, step: 0.05) {
                                    Text("Sharpen Strength")
                                }
                                .onChange(of: gStore.settings.sharpenStrength) {
                                    saveAction()
                                }
                                Text(String(format: "%.2f", gStore.settings.sharpenStrength))
                                    .frame(width: 50)
                            }
                        }

                        Button {
                            openWindow(id: "InputDebug")
                        } label: {
                            Label("Controller Input Debug", systemImage: "gamecontroller")
                        }
                        .padding(.top)
                    }
                    .frame(minWidth: 450)
                    .padding()
                }
                .tabItem {
                    Label("Advanced Settings", systemImage: "gearshape")
                }

                VStack {
                    Text("Help and Information:")
                        .font(.system(size: 20, weight: .bold))
                    Text("Need help setting up your PC for ALVR? Check out our getting started guide at:")
                    .frame(maxWidth: .infinity, alignment: .leading)
                    Link("https://github.com/alvr-org/ALVR/wiki/Installation-guide", destination: URL(string: "https://github.com/alvr-org/ALVR/wiki/Installation-guide")!)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    //.hoverEffect()
                    Text("Having trouble connecting? Framerate issues or stuttering? Check out our troubleshooting guide at:")
                    .frame(maxWidth: .infinity, alignment: .leading)
                    Link("https://github.com/alvr-org/ALVR/wiki/Troubleshooting", destination: URL(string: "https://github.com/alvr-org/ALVR/wiki/Troubleshooting")!)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    
                    Text("We also have Discord and Matrix chats for more complex troubleshooting and development discussion:")
                    .frame(maxWidth: .infinity, alignment: .leading)
                    Link("https://discord.gg/ALVR", destination: URL(string: "https://discord.gg/ALVR")!)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    Link("https://matrix.to/#/#alvr:ckie.dev?via=ckie.dev", destination: URL(string: "https://matrix.to/#/#alvr:ckie.dev?via=ckie.dev")!)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    
                    Text("\n\nALVR is licensed under the MIT license.\nCopyright (c) 2018-2019 polygraphene\nCopyright (c) 2020-2024 alvr-org")
                    .frame(maxWidth: .infinity, alignment: .leading)
                    Link("Click here for full license information", destination: URL(string: "https://raw.githubusercontent.com/alvr-org/ALVR/master/LICENSE")!)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(width: 450)
                .padding()
                .tabItem {
                    Label("Help and Information", systemImage: "questionmark.circle")
                }
            }
            .frame(minHeight: 600)
            .padding(.horizontal)
            
            VStack {
                Text("Connection Information:")
                    .font(.system(size: 20, weight: .bold))
                
                if eventHandler.hostname != "" && eventHandler.IP != "" {
                    let columns = [
                        GridItem(.fixed(150), alignment: .trailing),
                        GridItem(.fixed(150), alignment: .leading)
                    ]

                    LazyVGrid(columns: columns) {
                        Text("hostname:")
                        Text(eventHandler.hostname)
                        Text("IP:")
                        Text(eventHandler.IP)
                        Text("Client Protocol:")
                        Text(eventHandler.getMdnsProtocolId())
                        Text("Streamer Version:")
                        if eventHandler.hostAlvrVersion != "" {
                            Text(eventHandler.hostAlvrVersion)
                        }
                        else {
                            Text("Disconnected")
                        }
                        Text("")
                        Text("")
                    }
                    .frame(width: 250, alignment: .center)
                    .padding(.bottom)
                }
            }
            .frame(minHeight: 170)
        }
        .frame(minWidth: 650, maxWidth: 650)
        .glassBackgroundEffect()
        .onChange(of: scenePhase) {
            switch scenePhase {
            case .background:
                saveAction()
                break
            case .inactive:
                saveAction()
                break
            case .active:
                break
            @unknown default:
                break
            }
        }
        .task({
            applyRangeSettings()
        })
        
        EntryControls(saveAction: saveAction)
    }
}


/// Explains what the user has to switch in visionOS Settings so the controller Home (PS) button reaches games.
struct ControllerHomeButtonHint: View {
    @ObservedObject var status = ControllerHomeButtonStatus.shared

    var body: some View {
        Group {
            switch status.state {
            case .systemHandles:
                HStack {
                    Text("visionOS still handles the PS button. Set the controller in-app action to \"Defer to app\".")
                        .font(.footnote)
                    Button("Open Settings") {
                        status.openSettings()
                    }
                }
            case .deliveredToApp:
                Text("The PS button is sent to games.")
                    .font(.footnote)
            case .unknown:
                EmptyView()
            }
        }
        .task {
            // Reading the setting needs a connected controller; this stays unknown until one is.
            status.start()
        }
    }
}
