# sherpa-onnx

Kotlin API files and the arm64-v8a JNI library of [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
v2.0.4 (Apache-2.0), with ONNX Runtime (MIT) linked in statically.

- `*.kt` here: copied from `sherpa-onnx/kotlin-api/` at tag `v2.0.4`. `OfflineRecognizer.kt` leaves out
  the `getOfflineModelConfig` model list. The JNI code reads these classes by name, so
  `voiceinput-shared/consumer-rules.pro` keeps them from R8.
- `voiceinput-shared/src/main/jniLibs/arm64-v8a/libsherpa-onnx-jni.so`: from
  `sherpa-onnx-v2.0.4-android-static-link-onnxruntime.tar.bz2` on the v2.0.4 release.
  - archive sha256 `f2959b88ede92654116c19da10b0acc25022bbe399c289c257e080be3b15d77b`
  - library sha256 `98d8000a40d5593fe0d1d9f513d6ef383c10a912a000a2158fd0869058d981bd`

Only arm64-v8a is shipped. On other ABIs `SherpaModel` reports the device as not supported.

The app's code for it is `org.futo.voiceinput.shared.sherpa`. Models are imported as a zip, see
`tools/package-peel-listen.sh`.
