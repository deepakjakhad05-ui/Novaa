package com.nova.app

object LlamaEngine {
    private var loaded = false
    private var loadedModelPath: String? = null

    init {
        System.loadLibrary("llama_nova")
    }

    @Synchronized
    fun ensureLoaded(modelPath: String, threads: Int = 2, ctxSize: Int = 512): Boolean {
        if (loaded && loadedModelPath == modelPath) return true
        val ok = nativeInitModel(modelPath, threads, ctxSize)
        loaded = ok
        loadedModelPath = if (ok) modelPath else null
        return ok
    }

    @Synchronized
    fun generate(prompt: String, maxTokens: Int = 256): String {
        if (!loaded) return "ERROR: Model not loaded"
        return nativeGenerateReply(prompt, maxTokens)
    }

    @Synchronized
    fun release() {
        if (loaded) {
            nativeReleaseModel()
            loaded = false
            loadedModelPath = null
        }
    }

    private external fun nativeInitModel(modelPath: String, threads: Int, ctxSize: Int): Boolean
    private external fun nativeGenerateReply(prompt: String, maxTokens: Int): String
    private external fun nativeReleaseModel()
}
