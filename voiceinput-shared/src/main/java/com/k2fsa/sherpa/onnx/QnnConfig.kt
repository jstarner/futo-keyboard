// From k2-fsa/sherpa-onnx v2.0.4, sherpa-onnx/kotlin-api/QnnConfig.kt (Apache-2.0)
package com.k2fsa.sherpa.onnx

data class QnnConfig(
    var backendLib: String = "",
    var contextBinary: String = "",
    var systemLib: String = "",
    var htpPerfMode: Boolean = false,
)
