#include <jni.h>
#include <string>
#include <vector>
#include <cstring>
#include <android/log.h>
#include "llama.h"

#define LOG_TAG "NovaNative"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {
llama_model* g_model = nullptr;
llama_context* g_ctx = nullptr;
const llama_vocab* g_vocab = nullptr;
int g_n_ctx = 512;

void free_runtime() {
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    g_vocab = nullptr;
}
} // namespace

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_nova_app_LlamaEngine_nativeInitModel(
        JNIEnv* env,
        jobject /* thiz */,
        jstring modelPath,
        jint threads,
        jint ctxSize) {
    const char* path_cstr = env->GetStringUTFChars(modelPath, nullptr);
    if (!path_cstr) return JNI_FALSE;

    free_runtime();
    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;

    g_model = llama_model_load_from_file(path_cstr, model_params);
    env->ReleaseStringUTFChars(modelPath, path_cstr);

    if (!g_model) {
        LOGE("Failed to load GGUF model");
        return JNI_FALSE;
    }

    g_vocab = llama_model_get_vocab(g_model);
    g_n_ctx = ctxSize > 128 ? ctxSize : 512;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = g_n_ctx;
    ctx_params.n_threads = threads > 0 ? threads : 2;
    ctx_params.n_threads_batch = ctx_params.n_threads;

    g_ctx = llama_init_from_model(g_model, ctx_params);
    if (!g_ctx) {
        LOGE("Failed to create llama_context");
        free_runtime();
        return JNI_FALSE;
    }

    LOGI("Model initialized successfully");
    return JNI_TRUE;
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_nova_app_LlamaEngine_nativeGenerateReply(
        JNIEnv* env,
        jobject /* thiz */,
        jstring prompt,
        jint maxTokens) {
    if (!g_model || !g_ctx || !g_vocab) {
        return env->NewStringUTF("ERROR: Model context not ready");
    }

    const char* prompt_cstr = env->GetStringUTFChars(prompt, nullptr);
    std::string user_prompt(prompt_cstr ? prompt_cstr : "");
    if (prompt_cstr) env->ReleaseStringUTFChars(prompt, prompt_cstr);

    std::string formatted =
        "<|im_start|>system\nYou are NOVA, a helpful concise AI assistant.<|im_end|>\n"
        "<|im_start|>user\n" + user_prompt + "<|im_end|>\n"
        "<|im_start|>assistant\n";

    std::vector<llama_token> tokens(formatted.size() + 16);
    int n_prompt = llama_tokenize(
        g_vocab,
        formatted.c_str(),
        static_cast<int32_t>(formatted.size()),
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        true,
        true
    );
    if (n_prompt < 0) {
        tokens.resize(-n_prompt);
        n_prompt = llama_tokenize(
            g_vocab,
            formatted.c_str(),
            static_cast<int32_t>(formatted.size()),
            tokens.data(),
            static_cast<int32_t>(tokens.size()),
            true,
            true
        );
    }
    if (n_prompt <= 0) {
        return env->NewStringUTF("ERROR: Tokenization failed");
    }
    tokens.resize(n_prompt);

    llama_memory_clear(llama_get_memory(g_ctx), true);

    llama_batch batch = llama_batch_get_one(tokens.data(), n_prompt);
    if (llama_decode(g_ctx, batch) != 0) {
        return env->NewStringUTF("ERROR: Prompt decode failed");
    }

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    std::string reply;
    int limit = maxTokens > 0 ? maxTokens : 256;

    for (int i = 0; i < limit; ++i) {
        llama_token next_id = llama_sampler_sample(smpl, g_ctx, -1);
        if (llama_vocab_is_eog(g_vocab, next_id)) {
            break;
        }

        char buf[256];
        int n_chars = llama_token_to_piece(g_vocab, next_id, buf, sizeof(buf), 0, true);
        if (n_chars > 0) {
            reply.append(buf, n_chars);
        }

        llama_batch next_batch = llama_batch_get_one(&next_id, 1);
        if (llama_decode(g_ctx, next_batch) != 0) {
            break;
        }
    }

    llama_sampler_free(smpl);
    return env->NewStringUTF(reply.c_str());
}

extern "C"
JNIEXPORT void JNICALL
Java_com_nova_app_LlamaEngine_nativeReleaseModel(JNIEnv*, jobject) {
    free_runtime();
    llama_backend_free();
}
