package com.nova.app

object LlamaEngine {
    private var loaded = false

    init {
        System.loadLibrary("llama_nova")
    }

    fun ensureLoaded(modelPath: String, threads: Int = 2, ctxSize: Int = 512): Boolean {
        if (loaded) return true
        loaded = nativeInitModel(modelPath, threads, ctxSize)
        return loaded
    }

    fun generate(prompt: String, maxTokens: Int = 256): String {
        if (!loaded) return "ERROR: Model not loaded"
        return nativeGenerateReply(prompt, maxTokens)
    }

    fun release() {
        if (loaded) {
            nativeReleaseModel()
            loaded = false
        }
    }

    private external fun nativeInitModel(modelPath: String, threads: Int, ctxSize: Int): Boolean
    private external fun nativeGenerateReply(prompt: String, maxTokens: Int): String
    private external fun nativeReleaseModel()
}
