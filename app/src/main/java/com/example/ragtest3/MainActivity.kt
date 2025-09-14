package com.example.ragtest3

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.result.ActivityResultLauncher
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.example.ragtest3.databinding.ActivityMainBinding
import java.io.File
import java.io.IOException
import android.widget.TextView
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updateLayoutParams
import android.view.ViewGroup
import kotlin.math.roundToInt

private const val TAG = "UI"
private lateinit var openTree: ActivityResultLauncher<Uri?>

class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding
    private var handle: Long = 0
    private lateinit var tvPerf: TextView

    private lateinit var openDoc: ActivityResultLauncher<Array<String>>
    private lateinit var getContent: ActivityResultLauncher<String>

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        tvPerf = findViewById<TextView>(R.id.tvPerf)

        // 문서 선택 런처 등록
        openDoc = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            Log.d(TAG, "OpenDocument result: $uri")
            onModelPicked(uri, from = "OpenDocument")
        }
        getContent = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            Log.d(TAG, "GetContent result: $uri")
            onModelPicked(uri, from = "GetContent")
        }

        // 모델 선택 버튼
        binding.btnPickModel.setOnClickListener {
            Log.d(TAG, "PickModel clicked")
            Toast.makeText(this, "파일 선택 열기…", Toast.LENGTH_SHORT).show()
            try {
                openDoc.launch(arrayOf("application/octet-stream", "application/*", "*/*"))
            } catch (t: Throwable) {
                Log.e(TAG, "OpenDocument failed, try GetContent", t)
                getContent.launch("*/*")
            }
        }

        NativeLlama.setProgressListener(ProgressListener { tokens, elapsedMs, speed ->
            runOnUiThread {
                tvPerf.text = "tokens=$tokens  elapsed=${elapsedMs}ms  speed=%.2f tok/s".format(speed)
            }
        })

        // ✅ 질문(생성) 버튼 — 여기서 텍스트를 보내고 답을 받아옵니다
        binding.btnAsk.setOnClickListener {
            val prompt = binding.inputPrompt.text?.toString().orEmpty()
            Log.d(TAG, "Ask clicked. handle=$handle, prompt='${prompt.take(40)}'")

            if (handle == 0L) {
                binding.output.text = "모델이 아직 로드되지 않았어요."
                Log.e(TAG, "Handle is 0 (model not loaded)")
                return@setOnClickListener
            }
            if (prompt.isBlank()) {
                Toast.makeText(this, "질문을 입력하세요", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            binding.btnAsk.isEnabled = false
            binding.output.text = "생성 중..."

            Thread {
                try {
                    Log.d(TAG, "generate() start")
                    val t0 = System.currentTimeMillis()
                    val answer = NativeLlama.generate(handle, prompt, 32)
                    runOnUiThread {
                        if (answer.isBlank()) {
                            binding.output.text = "응답이 비어 있습니다. Logcat에서 'native-llama' 태그를 확인하세요.\n" +
                                    "• 모델/토크나이저 호환 문제일 수 있어요.\n" +
                                    "• 테스트로 'Hello' 같은 짧은 영문도 한번 시도해보세요."
                        } else {
                            binding.output.text = answer
                        }
                        binding.btnAsk.isEnabled = true
                    }
                    val ms = System.currentTimeMillis() - t0
                    Log.d(TAG, "generate() done in ${ms}ms, len=${answer.length}")
                    runOnUiThread {
                        binding.output.text = answer
                        binding.btnAsk.isEnabled = true
                    }
                } catch (t: Throwable) {
                    Log.e(TAG, "generate() failed", t)
                    runOnUiThread {
                        binding.output.text = "에러: ${t.message}"
                        binding.btnAsk.isEnabled = true
                    }
                }
            }.start()
        }
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.tvPerf)) { v, insets ->
            val topInset = insets.getInsets(
                WindowInsetsCompat.Type.statusBars() or WindowInsetsCompat.Type.displayCutout()
            ).top
            v.updateLayoutParams<ViewGroup.MarginLayoutParams> {
                topMargin = topInset + (12 * resources.displayMetrics.density).toInt()
            }
            insets
        }
    }


    private fun onModelPicked(uri: Uri?, from: String) {
        if (uri == null) {
            Log.w(TAG, "No uri returned ($from)")
            Toast.makeText(this, "선택이 취소됨", Toast.LENGTH_SHORT).show()
            return
        }
        Log.d(TAG, "URI from $from = $uri")

        try {
            // OpenDocument로 받은 경우 퍼미션 유지 시도 (GetContent는 보통 불필요)
            contentResolver.takePersistableUriPermission(
                uri, Intent.FLAG_GRANT_READ_URI_PERMISSION
            )
        } catch (_: SecurityException) { /* ignore */ }

        val dst = File(filesDir, "kanana.gguf")
        try {
            contentResolver.openInputStream(uri)?.use { input ->
                dst.outputStream().use { output -> input.copyTo(output) }
            }
            Toast.makeText(this, "모델 복사 완료: ${dst.absolutePath}", Toast.LENGTH_LONG).show()

            // 모델 초기화
            val threads = Runtime.getRuntime().availableProcessors().coerceAtMost(8)
            handle = NativeLlama.init(dst.absolutePath, /*nCtx*/ 2048, /*nThreads*/ threads)
            Toast.makeText(this,
                if (handle == 0L) "모델 로드 실패" else "모델 로드 성공", Toast.LENGTH_SHORT
            ).show()
            Log.d(TAG, "init handle=$handle (threads=$threads)")
        } catch (e: IOException) {
            Log.e(TAG, "Copy model failed", e)
            Toast.makeText(this, "파일 복사 실패: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    override fun onDestroy() {
        if (handle != 0L) NativeLlama.free(handle)
        NativeLlama.setProgressListener(null)
        super.onDestroy()
    }
}
