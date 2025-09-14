// app/src/main/cpp/native-llama.cpp
#include <jni.h>
#include <string>
#include <vector>
#include <algorithm>
#include "llama.h"
#include <android/log.h>
#include <thread>
#include <chrono>
#include <cstdlib>
#include <string>
#include <cstdint>

#if defined(__ANDROID__)
#include <dlfcn.h>    // dlopen, dlerror, RTLD_*
#include <stdlib.h>   // setenv
// 빌드 환경에 따라 RTLD_*가 비어있으면 안전하게 정의
#ifndef RTLD_NOW
#define RTLD_NOW 2
#endif
#ifndef RTLD_LOCAL
#define RTLD_LOCAL 0
#endif
#endif

#define NLOG_TAG "native-llama"
#define NLOGD(...) __android_log_print(ANDROID_LOG_DEBUG, NLOG_TAG, __VA_ARGS__)
#define NLOGE(...) __android_log_print(ANDROID_LOG_ERROR, NLOG_TAG, __VA_ARGS__)
static void log_vulkan_build_flags() {
#if defined(GGML_USE_VULKAN)
    NLOGD("VULKAN BUILD: GGML_USE_VULKAN is DEFINED (Vulkan backend compiled in)");
#else
    NLOGD("VULKAN BUILD: GGML_USE_VULKAN is NOT defined (no Vulkan in this build)");
#endif
}

static bool g_backend_inited = false;
static void log_llama_system_info() {
    const char* info = llama_print_system_info();
    if (info) NLOGD("LLAMA SYS:\n%s", info);
}
using clock_ = std::chrono::steady_clock;
using ms     = std::chrono::milliseconds;

struct LlamaHandle {
    llama_model*  model = nullptr;
    llama_context* ctx  = nullptr;
    const llama_vocab* vocab = nullptr;
};
static JavaVM* g_vm = nullptr;
static jobject g_listener = nullptr;

jint JNI_OnLoad(JavaVM* vm, void*) {
    g_vm = vm;
    return JNI_VERSION_1_6;
}


extern "C" JNIEXPORT void JNICALL
Java_com_example_ragtest3_NativeLlama_setProgressListener(JNIEnv* env, jclass, jobject listener) {
    if (g_listener) { env->DeleteGlobalRef(g_listener); g_listener = nullptr; }
    if (listener)   { g_listener = env->NewGlobalRef(listener); }
}

static void notify_progress(int tokens, int64_t elapsed_ms, double speed_tok_s) {
    if (!g_vm || !g_listener) return;

    JNIEnv* env = nullptr;
    bool attached = false;
    if (g_vm->GetEnv((void**)&env, JNI_VERSION_1_6) != JNI_OK) {
        if (g_vm->AttachCurrentThread(&env, nullptr) != JNI_OK) return;
        attached = true;
    }

    jclass cls = env->GetObjectClass(g_listener);
    jmethodID mid = env->GetMethodID(cls, "onProgress", "(IJD)V"); // int,long,double -> void
    if (mid) {
        env->CallVoidMethod(g_listener, mid,
                            (jint)tokens, (jlong)elapsed_ms, (jdouble)speed_tok_s);
    }

    if (attached) g_vm->DetachCurrentThread();
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_ragtest3_NativeLlama_init(
        JNIEnv* env, jobject /*thiz*/, jstring jpath, jint n_ctx, jint n_threads) {

    if (!g_backend_inited) {
        llama_backend_init();
        g_backend_inited = true;
        NLOGD("llama_backend_init()");
    }

    const char* cpath = env->GetStringUTFChars(jpath, nullptr);
    NLOGD("init() called");
    llama_log_set([](ggml_log_level level, const char* msg, void*){
        __android_log_print(ANDROID_LOG_DEBUG, "ggml", "%s", msg);
    }, nullptr);

    setenv("GGML_VULKAN_DEBUG", "1", 1);           // 런타임 디버그 로그
    setenv("GGML_VULKAN_CHECK_RESULTS", "1", 1);   // 커널 검증(문제시만 켜두기)
    void* vk = dlopen("libvulkan.so", RTLD_NOW);
    NLOGD("VULKAN dlopen libvulkan.so -> %p", vk);
    if (!vk) NLOGE("VULKAN dlerror: %s", dlerror());

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only   = false;
    mparams.use_mmap     = true;    // 옵션
    mparams.use_mlock    = false;   // 옵션
    mparams.main_gpu     = 0;       // 단말의 첫 번째 GPU
    mparams.n_gpu_layers = -1; // -1이면 가능한 한 많이 오프로딩

    // ✅ 새로운 API로 모델 로드
    llama_model* model = llama_model_load_from_file(cpath, mparams);
    env->ReleaseStringUTFChars(jpath, cpath);
    if (!model) {
        NLOGE("llama_model_load_from_file failed");
        return 0;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 512;   // 4096 → 1024로 줄이면 크게 빨라져요(테스트용)
    cparams.n_threads = 6;
    cparams.n_batch = 1024;    // 기본값보다 크게 (= 디코드 효율 ↑)
    cparams.n_ubatch  = 256;  // 생성 중 마이크로배치 (256~1024 사이 실험)
    cparams.no_perf    = false; // 내부 퍼프 타이머 수집

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        NLOGE("llama_init_from_model failed");
        llama_model_free(model);
        return 0;
    }

    NLOGD("SYSINFO: %s", llama_print_system_info());
    #if defined(GGML_USE_VULKAN)
    NLOGD("GGML_USE_VULKAN compiled: GPU 오프로딩을 시도합니다 (n_gpu_layers=%d).", mparams.n_gpu_layers);
    #else
    NLOGD("Vulkan 미컴파일: CPU 전용 동작 (n_gpu_layers=%d 무시됨).", mparams.n_gpu_layers);
    #endif

    // ✅ 모델에서 vocab 가져오기
    const llama_vocab* vocab = llama_model_get_vocab(model);
    if (!vocab) {
        NLOGE("llama_model_get_vocab failed");
        llama_free(ctx);
        llama_model_free(model);
        return 0;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    NLOGD("init() success. n_vocab=%d", (int)n_vocab);


    auto* h = new LlamaHandle();

    h->model = model;
    h->ctx   = ctx;
    h->vocab = vocab;
    NLOGD("h=%p model=%p ctx=%p vocab=%p", (void*)h, (void*)h->model, (void*)h->ctx, (void*)h->vocab);
    log_vulkan_build_flags();
    log_llama_system_info();
    return reinterpret_cast<jlong>(h);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_ragtest3_NativeLlama_free(
        JNIEnv*, jobject, jlong handlePtr) {
    auto* h = reinterpret_cast<LlamaHandle*>(handlePtr);
    if (!h) return;
    if (h->ctx)   llama_free(h->ctx);
    if (h->model) llama_model_free(h->model);
    delete h;
}

static void batch_add_one(llama_batch& batch, llama_token tok, int pos, int seq_id, bool want_logits) {
    batch.token[0]    = tok;
    batch.pos[0]      = pos;
    batch.n_seq_id[0] = 1;
    batch.seq_id[0][0]= seq_id;
    batch.logits[0]   = want_logits ? 1 : 0;
    batch.n_tokens    = 1;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_ragtest3_NativeLlama_generate(
        JNIEnv* env, jobject /*thiz*/, jlong handlePtr, jstring jprompt, jint jn_predict) {

    NLOGD("generate() start");
    auto* h = reinterpret_cast<LlamaHandle*>(handlePtr);
    if (!h || !h->ctx || !h->vocab || !h->model) {
        NLOGE("handle/ctx/vocab/model null");
        return env->NewStringUTF("");
    }

    const char* cprompt = env->GetStringUTFChars(jprompt, nullptr);
    std::string prompt = cprompt ? std::string(cprompt) : std::string();
    env->ReleaseStringUTFChars(jprompt, cprompt);

    // 빈 문자열 보호
    if (prompt.empty()) prompt = "Hello";

    const int n_predict = jn_predict > 0 ? jn_predict : 64;
    const int n_ctx     = llama_n_ctx(h->ctx);

    auto t_all0    = clock_::now();   // 전체
    auto t_tok0    = t_all0;

    // ---- 토크나이즈 (vocab 기반) ----
    // 일부 버전은 text_len=-1 미지원일 수 있어 명시 길이를 전달
    int32_t n_req = 0;
    bool add_special = true;

    // 시도 #1: add_special=true
    int32_t n_try1 = llama_tokenize(h->vocab, prompt.c_str(), (int32_t)prompt.size(),
                                    nullptr, 0, /*add_special=*/true, false);

    // n_try1이 0이거나 양수이면 실패로 간주하고 fallback
    if (n_try1 < 0) {
        n_req = n_try1;
    } else {
        NLOGE("tokenize #1 failed. fallback #2");
        // 시도 #2: add_special=false
        int32_t n_try2 = llama_tokenize(h->vocab, prompt.c_str(), (int32_t)prompt.size(),
                                        nullptr, 0, /*add_special=*/false, false);
        if (n_try2 < 0) {
            n_req = n_try2;
            add_special = false; // fallback이 성공했으므로 이 옵션을 기억
        } else {
            // 두 번째 시도도 실패하면 다른 방법을 찾거나 최종 에러 처리
            NLOGE("tokenize #2 also failed.");
            // 필요하다면 여기에 세 번째 fallback 로직(앞에 공백 추가)을 구현
        }
    }

    if (n_req == 0) {
        // 모든 시도가 실패한 경우
        NLOGE("All tokenization attempts failed.");
    }

    int n_alloc = -n_req;

    // ---- 실제 프롬프트 토큰 생성 ----
    std::vector<llama_token> tokens(n_alloc);
    llama_tokenize(h->vocab, prompt.c_str(), (int32_t)prompt.size(),
                   tokens.data(), n_alloc,
                    add_special, /*parse_special=*/false);

    auto t_tok1 = clock_::now();
    NLOGD("TIME tokenization=%lldms",
          (long long)std::chrono::duration_cast<ms>(t_tok1 - t_tok0).count());

    // 컨텍스트 초과 방지 (마진 8)
    if ((int)tokens.size() > n_ctx - 8) {
        const int start = (int)tokens.size() - (n_ctx - 8);
        NLOGD("prompt too long: trimming tokens from %d to %d", (int)tokens.size(), n_ctx - 8);
        tokens.erase(tokens.begin(), tokens.begin() + start);
    }
    NLOGD("prompt bytes=%d, tokens=%d, n_ctx=%d", (int)prompt.size(), (int)tokens.size(), n_ctx);

    // ---- 배치(capacity = n_ctx) 준비 & 프롬프트 디코드 ----
    llama_batch batch = llama_batch_init(/*n_tokens_cap=*/n_ctx, /*embd=*/0, /*n_seq_max=*/1);

    // 프롬프트 주입
    auto t_prefill0 = clock_::now();
    for (int i = 0; i < (int)tokens.size(); ++i) {
        batch.token[i]    = tokens[i];
        batch.pos[i]      = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0]= 0;
        batch.logits[i]   = (i == (int)tokens.size() - 1);
    }
    batch.n_tokens = (int32_t)tokens.size();

    if (llama_decode(h->ctx, batch) != 0) {
        NLOGE("decode(prompt) failed");
        llama_batch_free(batch);
        return env->NewStringUTF("");
    }
    NLOGD("DECODE OK. Re-check system info (post-init)...");
    log_llama_system_info();

    // ---- 생성 루프 ----
    auto t_prefill1 = clock_::now();
    NLOGD("TIME prefill(decode prompt)=%lldms",
          (long long)std::chrono::duration_cast<ms>(t_prefill1 - t_prefill0).count());
    std::string out;
    const int n_tok = llama_vocab_n_tokens(h->vocab);
    int pos = (int)tokens.size();

    NLOGD("VULKAN BUILD: GGML_USE_VULKAN is %s",
          #ifdef GGML_USE_VULKAN
                  "DEFINED"
          #else
            "NOT DEFINED"
          #endif
    );

    int gen_tokens = 0;
    auto t_gen0    = clock_::now();
    auto t_lastLog = t_gen0;

    auto t0 = clock_::now();
    auto last_report = t0;

    for (int i = 0; i < n_predict; ++i, ++pos) {
        float* logits = llama_get_logits(h->ctx);   // ✅ 버전 호환
        if (!logits) { NLOGE("logits null"); break; }
        auto now = clock_::now();
        auto elapsed_ms = (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(now - t0).count();
        double speed = (elapsed_ms > 0) ? (gen_tokens * 1000.0) / (double)elapsed_ms : 0.0;

        int best_id = 0; float best = -1e30f;
        for (int t = 0; t < n_tok; ++t) if (logits[t] > best) { best = logits[t]; best_id = t; }

        if (best_id == llama_vocab_eos(h->vocab)) { NLOGD("EOS reached"); break; }

        char buf[256];
        int got = llama_token_to_piece(h->vocab, best_id, buf, (int)sizeof(buf),
                /*lstrip=*/0, /*special=*/false);
        if (got > 0) out.append(buf, got);

        gen_tokens++;
        if (std::chrono::duration_cast<ms>(now - t_lastLog).count() >= 500) {
            auto msGen = std::chrono::duration_cast<ms>(now - t_gen0).count();
            double tps = msGen > 0 ? (gen_tokens * 1000.0) / (double)msGen : 0.0;
            NLOGD("PROG gen_tokens=%d, elapsed=%lldms, speed=%.2f tok/s",
                  gen_tokens, (long long)msGen, tps);
            notify_progress(gen_tokens, (int64_t)elapsed_ms, speed);

            t_lastLog = now;
        }

        // pos가 n_ctx를 넘으면 간단히 중단(슬라이딩 윈도우 구현 전엔 안전하게)
        if (pos >= n_ctx - 1) { NLOGD("ctx limit reached at pos=%d", pos); break; }

        // 다음 토큰 1개 디코드
        batch.n_tokens    = 1;
        batch.token[0]    = best_id;
        batch.pos[0]      = pos;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0]= 0;
        batch.logits[0]   = true;

        if (llama_decode(h->ctx, batch) != 0) {
            NLOGE("decode(gen) failed at %d", i);
            break;
        }
    }

    auto t_gen1 = clock_::now();
    auto t_all1 = t_gen1;

    llama_batch_free(batch);
    // 최종 요약 로그
    auto msTok   = std::chrono::duration_cast<ms>(t_tok1   - t_tok0).count();
    auto msPref  = std::chrono::duration_cast<ms>(t_prefill1 - t_prefill0).count();
    auto msGen   = std::chrono::duration_cast<ms>(t_gen1   - t_gen0).count();
    auto msAll   = std::chrono::duration_cast<ms>(t_all1   - t_all0).count();
    double tps   = msGen > 0 ? (gen_tokens * 1000.0) / (double)msGen : 0.0;

    NLOGD("TIME total=%lldms (tokenize=%lldms, prefill=%lldms, generate=%lldms), "
          "gen_tokens=%d, speed=%.2f tok/s",
          (long long)msAll, (long long)msTok, (long long)msPref, (long long)msGen,
          gen_tokens, tps);
    return env->NewStringUTF(out.c_str());
}
