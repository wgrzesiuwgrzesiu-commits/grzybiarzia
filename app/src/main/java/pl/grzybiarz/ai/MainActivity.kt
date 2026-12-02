package pl.grzybiarz.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.*
import android.os.Bundle
import android.util.AttributeSet
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import java.nio.FloatBuffer
import java.util.concurrent.Executors
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

data class Detection(val rect: RectF, val label: String, val score: Float, val color: Int)

class OverlayView(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    var detections: List<Detection> = emptyList()
    private val boxPaint = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 8f }
    private val bgPaint = Paint().apply { style = Paint.Style.FILL }
    private val textPaint = Paint().apply { color = Color.WHITE; textSize = 44f; isFakeBoldText = true }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        for (d in detections) {
            boxPaint.color = d.color
            bgPaint.color = d.color
            val left = d.rect.left * width
            val top = d.rect.top * height
            val right = d.rect.right * width
            val bottom = d.rect.bottom * height
            canvas.drawRect(left, top, right, bottom, boxPaint)
            val txt = "${d.label} ${(d.score * 100).toInt()}%"
            val tw = textPaint.measureText(txt)
            canvas.drawRect(left, max(0f, top - 56f), left + tw + 24f, top, bgPaint)
            canvas.drawText(txt, left + 12f, max(42f, top - 14f), textPaint)
        }
    }
}

class MainActivity : AppCompatActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var overlayView: OverlayView
    private lateinit var infoText: TextView
    private var threshold = 0.45f
    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private val executor = Executors.newSingleThreadExecutor()
    private val classes = listOf("jadalny", "nieznany_grzyb", "trujacy")

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = FrameLayout(this)
        previewView = PreviewView(this)
        overlayView = OverlayView(this)

        val bottomPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#CC111111"))
            setPadding(36, 24, 36, 36)
        }
        infoText = TextView(this).apply {
            text = "Czułość wykrywania: 45% | Skieruj kamerę na grzyba"
            setTextColor(Color.WHITE)
            textSize = 15f
        }
        val seekBar = SeekBar(this).apply {
            max = 85
            progress = 45
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(s: SeekBar?, p: Int, fromUser: Boolean) {
                    threshold = max(15, p) / 100f
                    infoText.text = "Czułość wykrywania: ${(threshold * 100).toInt()}%"
                }
                override fun onStartTrackingTouch(s: SeekBar?) {}
                override fun onStopTrackingTouch(s: SeekBar?) {}
            })
        }
        bottomPanel.addView(infoText)
        bottomPanel.addView(seekBar)

        root.addView(previewView, FrameLayout.LayoutParams(-1, -1))
        root.addView(overlayView, FrameLayout.LayoutParams(-1, -1))
        root.addView(bottomPanel, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))
        setContentView(root)

        executor.execute {
            try {
                ortEnv = OrtEnvironment.getEnvironment()
                val modelBytes = assets.open("Grzyby2_mobile.onnx").readBytes()
                ortSession = ortEnv?.createSession(modelBytes, OrtSession.SessionOptions())
                runOnUiThread { infoText.text = "Model gotowy! Czułość: 45%" }
            } catch (e: Exception) {
                runOnUiThread { infoText.text = "Błąd ładowania modelu: ${e.message}" }
            }
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 10)
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) startCamera()
        else Toast.makeText(this, "Wymagany dostęp do kamery!", Toast.LENGTH_LONG).show()
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val analyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { it.setAnalyzer(executor) { image -> analyzeFrame(image) } }
            cameraProvider.unbindAll()
            cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analyzer)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyzeFrame(image: ImageProxy) {
        val session = ortSession ?: run { image.close(); return }
        val env = ortEnv ?: run { image.close(); return }
        try {
            val bmp = image.toBitmap()
            val matrix = Matrix().apply { postRotate(image.imageInfo.rotationDegrees.toFloat()) }
            val rotated = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
            val scaled = Bitmap.createScaledBitmap(rotated, 384, 384, true)

            val floatBuffer = FloatBuffer.allocate(3 * 384 * 384)
            val pixels = IntArray(384 * 384)
            scaled.getPixels(pixels, 0, 384, 0, 0, 384, 384)
            val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
            val std = floatArrayOf(0.229f, 0.224f, 0.225f)

            for (c in 0..2) {
                for (i in pixels.indices) {
                    val v = when (c) {
                        0 -> ((pixels[i] shr 16) and 0xFF) / 255f
                        1 -> ((pixels[i] shr 8) and 0xFF) / 255f
                        else -> (pixels[i] and 0xFF) / 255f
                    }
                    floatBuffer.put((v - mean[c]) / std[c])
                }
            }
            floatBuffer.rewind()

            val inputName = session.inputNames.iterator().next()
            val tensor = OnnxTensor.createTensor(env, floatBuffer, longArrayOf(1, 3, 384, 384))
            val results = session.run(mapOf(inputName to tensor))

            val boxesRaw = (results[0].value as Array<Array<FloatArray>>)[0]
            val logitsRaw = (results[1].value as Array<Array<FloatArray>>)[0]
            val found = mutableListOf<Detection>()

            for (i in boxesRaw.indices) {
                var bestIdx = 0
                var bestProb = 0f
                for (c in logitsRaw[i].indices) {
                    val prob = 1f / (1f + exp(-logitsRaw[i][c]))
                    if (prob > bestProb) { bestProb = prob; bestIdx = c }
                }
                if (bestProb >= threshold && bestIdx < classes.size) {
                    val cx = boxesRaw[i][0]; val cy = boxesRaw[i][1]
                    val w = boxesRaw[i][2]; val h = boxesRaw[i][3]
                    val rect = RectF(max(0f, cx - w / 2f), max(0f, cy - h / 2f), min(1f, cx + w / 2f), min(1f, cy + h / 2f))
                    val lbl = classes[bestIdx]
                    val col = when (lbl) {
                        "jadalny" -> Color.parseColor("#2E7D32")
                        "trujacy" -> Color.parseColor("#C62828")
                        else -> Color.parseColor("#F9A825")
                    }
                    found.add(Detection(rect, lbl, bestProb, col))
                }
            }
            tensor.close()
            results.close()
            runOnUiThread {
                overlayView.detections = found
                overlayView.invalidate()
            }
        } catch (_: Exception) {
        } finally {
            image.close()
        }
    }
}
