package com.nova.app

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.os.Bundle
import android.webkit.JavascriptInterface
import android.webkit.PermissionRequest
import android.webkit.WebChromeClient
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : AppCompatActivity() {

    private lateinit var webView: WebView
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        requestAudioPermissionIfNeeded()

        webView = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.mediaPlaybackRequiresUserGesture = false
            settings.mixedContentMode = WebSettings.MIXED_CONTENT_ALWAYS_ALLOW
            settings.allowFileAccess = true

            webViewClient = WebViewClient()
            webChromeClient = object : WebChromeClient() {
                override fun onPermissionRequest(request: PermissionRequest?) {
                    request?.grant(request.resources)
                }
            }

            addJavascriptInterface(NovaBridge(), "NovaNative")
            loadUrl("file:///android_asset/nova.html")
        }

        setContentView(webView)
    }

    private fun requestAudioPermissionIfNeeded() {
        val granted = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED

        if (!granted) {
            ActivityCompat.requestPermissions(
                this,
                arrayOf(Manifest.permission.RECORD_AUDIO),
                1001
            )
        }
    }

    private fun resolveModelFile(fileName: String): File {
        val externalDir = getExternalFilesDir(null) ?: filesDir
        return File(externalDir, fileName)
    }

    private fun jsEscape(value: String): String {
        return value
            .replace("\\", "\\\\")
            .replace("'", "\\'")
            .replace("\r", "\\r")
            .replace("\n", "\\n")
    }

    inner class NovaBridge {
        @JavascriptInterface
        fun modelStatus(fileName: String = "qwen-0.5b.gguf"): String {
            val f = resolveModelFile(fileName)
            return if (f.exists()) "READY:${f.absolutePath}" else "MISSING:${f.absolutePath}"
        }

        @JavascriptInterface
        fun askNova(prompt: String, callbackExpr: String = "window.onNovaNativeReply") {
            scope.launch {
                val reply = withContext(Dispatchers.IO) {
                    val modelFile = resolveModelFile("qwen-0.5b.gguf")
                    if (!modelFile.exists()) {
                        "मॉडल नहीं मिला। कृपया इसे यहाँ रखें:\n${modelFile.absolutePath}"
                    } else {
                        val ok = LlamaEngine.ensureLoaded(
                            modelPath = modelFile.absolutePath,
                            threads = 2,
                            ctxSize = 512
                        )
                        if (!ok) {
                            "Native llama मॉडल लोड नहीं हो सका।"
                        } else {
                            LlamaEngine.generate(prompt, maxTokens = 256)
                        }
                    }
                }

                val safe = jsEscape(reply)
                webView.evaluateJavascript("$callbackExpr('$safe');", null)
            }
        }
    }

    override fun onDestroy() {
        scope.cancel()
        LlamaEngine.release()
        super.onDestroy()
    }
}
