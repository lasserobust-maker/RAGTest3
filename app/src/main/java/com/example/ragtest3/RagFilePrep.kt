package com.example.ragtest3

import android.content.Context
import android.net.Uri
import android.util.Log
import androidx.documentfile.provider.DocumentFile
import java.io.File
import java.io.IOException

private const val TAG = "RagFilePrep"

/** 앱 내부에서 사용할 경로들 */
data class RagEnv(
    val ggufPath: String,
    val onnxPath: String,
    val tokenizerPath: String,
    val embedsPath: String,
    val metaPath: String,
    val promptRulesPath: String?,      // 없으면 null 허용
    val postRulesPath: String?,        // 없으면 null 허용
    val sourceTree: Uri
)

/**
 * 사용자가 ACTION_OPEN_DOCUMENT_TREE 로 고른 app_export 트리를 검사하고
 * 필요한 파일들을 app/files/rag/ 로 복사한 뒤 RagEnv 를 돌려준다.
 *
 * 기대 구조:
 * app_export/
 *   models/
 *     LLM/                 -> *.gguf (첫 번째 gguf 사용)
 *     e5-onnx/             -> e5-small.onnx, tokenizer.json
 *   search/                -> meta.json, chunks_embeds_*.bin
 *   rules/                 -> prompt_rules.txt, postprocess_rules.txt (선택)
 */
object RagFilePrep {

    fun prepare(context: Context, treeUri: Uri): Result<RagEnv> {
        val tree = DocumentFile.fromTreeUri(context, treeUri)
            ?: return fail("Invalid tree uri")

        fun child(dir: DocumentFile, name: String): DocumentFile? =
            dir.listFiles().firstOrNull { it.name?.equals(name, ignoreCase = true) == true }

        // top-level
        val models = child(tree, "models") ?: return fail("Missing 'models/'")
        val search = child(tree, "search") ?: return fail("Missing 'search/'")
        val rules = child(tree, "rules") // optional

        // models/*
        val llmDir = child(models, "LLM") ?: return fail("Missing 'models/LLM/'")
        val e5Dir  = child(models, "e5-onnx") ?: return fail("Missing 'models/e5-onnx/'")

        // pick files
        val gguf = llmDir.listFiles().firstOrNull { it.name?.endsWith(".gguf", true) == true }
            ?: return fail("No .gguf in models/LLM/")

        val onnx = e5Dir.listFiles().firstOrNull { it.name?.endsWith(".onnx", true) == true }
            ?: return fail("No *.onnx in models/e5-onnx/")

        val tokJson = e5Dir.listFiles().firstOrNull { it.name?.equals("tokenizer.json", true) == true }
            ?: return fail("Missing tokenizer.json in models/e5-onnx/")

        val metaJson = search.listFiles().firstOrNull { it.name?.equals("meta.json", true) == true }
            ?: return fail("Missing meta.json in search/")

        val embedsBin = search.listFiles().firstOrNull {
            val n = it.name?.lowercase()
            n != null && n.startsWith("chunks_embeds_") && n.endsWith(".bin")
        } ?: return fail("Missing chunks_embeds_*.bin in search/")

        val promptRules = rules?.listFiles()?.firstOrNull { it.name?.equals("prompt_rules.txt", true) == true }
        val postRules   = rules?.listFiles()?.firstOrNull { it.name?.equals("postprocess_rules.txt", true) == true }

        // copy to app private dir
        val dstDir = File(context.filesDir, "rag").apply { mkdirs() }
        val ggufDst  = File(dstDir, "model.gguf")
        val onnxDst  = File(dstDir, "e5-small.onnx")
        val tokDst   = File(dstDir, "tokenizer.json")
        val metaDst  = File(dstDir, "meta.json")
        val embDst   = File(dstDir, "chunks_embeds.bin")
        val prDst    = File(dstDir, "prompt_rules.txt")
        val poDst    = File(dstDir, "postprocess_rules.txt")

        copyDocFile(context, gguf, ggufDst)
        copyDocFile(context, onnx, onnxDst)
        copyDocFile(context, tokJson, tokDst)
        copyDocFile(context, metaJson, metaDst)
        copyDocFile(context, embedsBin, embDst)
        promptRules?.let { copyDocFile(context, it, prDst) }
        postRules?.let { copyDocFile(context, it, poDst) }

        val env = RagEnv(
            ggufPath = ggufDst.absolutePath,
            onnxPath = onnxDst.absolutePath,
            tokenizerPath = tokDst.absolutePath,
            embedsPath = embDst.absolutePath,
            metaPath = metaDst.absolutePath,
            promptRulesPath = if (prDst.exists()) prDst.absolutePath else null,
            postRulesPath = if (poDst.exists()) poDst.absolutePath else null,
            sourceTree = treeUri
        )
        Log.i(TAG, "Prepared RAG env at ${dstDir.absolutePath}")
        return Result.success(env)
    }

    private fun copyDocFile(context: Context, src: DocumentFile, dst: File) {
        Log.d(TAG, "Copy ${src.name} -> ${dst.absolutePath}")
        context.contentResolver.openInputStream(src.uri).use { input ->
            if (input == null) throw IOException("Cannot open ${src.uri}")
            dst.outputStream().use { out -> input.copyTo(out) }
        }
    }

    private fun <T> fail(msg: String): Result<T> =
        Result.failure(IllegalStateException(msg))
}


