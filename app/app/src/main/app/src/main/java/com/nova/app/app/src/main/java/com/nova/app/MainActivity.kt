package com.nova.app

import android.annotation.SuppressLint
import android.os.Bundle
import android.webkit.JavascriptInterface
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.appcompat.app.AppCompatActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : AppCompatActivity() {

    private lateinit var webView: WebView
    private val uiScope = CoroutineScope(Dispatchers.Main + Job())

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        webView = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = true
            settings.mixedContentMode = WebSettings.MIXED_CONTENT_ALWAYS_ALLOW
            webViewClient = WebViewClient()
            addJavascriptInterface(NovaBridge(), "NovaNative")
        }
        setContentView(webView)
        webView.loadUrl("file:///android_asset/nova.html")
    }

    private fun defaultModelFile(): File {
        val dir = getExternalFilesDir(null) ?: filesDir
        return File(dir, "qwen-0.5b.gguf")
    }

    private fun sendToJs(fn: String, payload: String) {
        val escaped = payload
            .replace("\\", "\\\\")
            .replace("'", "\\'")
            .replace("\n", "\\n")
            .replace("\r", "")
        webView.post {
            webView.evaluateJavascript("window.$fn && window.$fn('$escaped');", null)
        }
    }

    inner class NovaBridge {
        @JavascriptInterface
        fun checkModel(): String {
            val f = defaultModelFile()
            return if (f.exists() && f.length() > 0) "READY:${f.absolutePath}" else "MISSING:${f.absolutePath}"
        }

        @JavascriptInterface
        fun loadModel() {
            uiScope.launch {
                val f = defaultModelFile()
                if (!f.exists() || f.length() == 0L) {
                    sendToJs("onNovaStatus", "Model missing: ${f.absolutePath}")
                    return@launch
                }
                sendToJs("onNovaStatus", "Loading model...")
                val ok = withContext(Dispatchers.IO) {
                    LlamaEngine.ensureLoaded(f.absolutePath, threads = 2, ctxSize = 512)
                }
                sendToJs("onNovaStatus", if (ok) "Model ready (offline)" else "Failed to load model")
            }
        }

        @JavascriptInterface
        fun ask(prompt: String) {
            uiScope.launch {
                val f = defaultModelFile()
                if (!f.exists() || f.length() == 0L) {
                    sendToJs("onNovaReply", "Model फ़ाइल नहीं मिली: ${f.absolutePath}")
                    return@launch
                }
                val reply = withContext(Dispatchers.IO) {
                    val loaded = LlamaEngine.ensureLoaded(f.absolutePath, threads = 2, ctxSize = 512)
                    if (!loaded) {
                        "Model load नहीं हो सका।"
                    } else {
                        LlamaEngine.generate(prompt, maxTokens = 256)
                    }
                }
                sendToJs("onNovaReply", reply)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        LlamaEngine.release()
    }
}
