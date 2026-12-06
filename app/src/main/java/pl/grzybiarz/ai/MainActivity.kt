package pl.grzybiarz.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.Manifest
import android.content.ContentValues
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.*
import android.hardware.camera2.CaptureRequest
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.*
import android.provider.MediaStore
import android.util.AttributeSet
import android.util.Size
import android.view.Gravity
import android.view.View
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import java.nio.FloatBuffer
import java.text.SimpleDateFormat
import java.util.*
import java.util.concurrent.Executors
import kotlin.math.*

data class Detection(val rect: RectF, val label: String, val score: Float, val color: Int)

class OverlayView(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    var detections: List<Detection> = emptyList()
    var imageWidth: Int = 1
    var imageHeight: Int = 1
    private val boxPaint = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 8f }
    private val bgPaint = Paint().apply { style = Paint.Style.FILL }
    private val textPaint = Paint().apply { color = Color.WHITE; textSize = 44f; isFakeBoldText = true }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (width <= 0 || height <= 0 || imageWidth <= 0 || imageHeight <= 0) return
        val scale = max(width.toFloat() / imageWidth, height.toFloat() / imageHeight)
        val scaledW = imageWidth * scale
        val scaledH = imageHeight * scale
        val offsetX = (width - scaledW) / 2f
        val offsetY = (height - scaledH) / 2f

        for (d in detections) {
            boxPaint.color = d.color
            bgPaint.color = d.color
            val left = d.rect.left * scaledW + offsetX
            val top = d.rect.top * scaledH + offsetY
            val right = d.rect.right * scaledW + offsetX
            val bottom = d.rect.bottom * scaledH + offsetY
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
    private lateinit var saveTrainBtn: Button
    private lateinit var lastHitPreview: ImageView
    private lateinit var lastHitLabel: TextView

    private var sensitivity = 40
    private var threshold = 0.60f
    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private val executor = Executors.newSingleThreadExecutor()
    private val classes = listOf("tlo", "jadalny", "nieznany_grzyb", "trujacy")

    private var lastDetections: List<Detection> = emptyList()
    private var lastDetectionTime: Long = 0L
    private var lastAlertTime: Long = 0L
    private var toneGen: ToneGenerator? = null

    @Volatile private var latestFrameBitmap: Bitmap? = null
    private var savedCount = 0

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        try { toneGen = ToneGenerator(AudioManager.STREAM_NOTIFICATION, 95) } catch (_: Exception) {}

        val root = FrameLayout(this)
        previewView = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FILL_CENTER }
        overlayView = OverlayView(this)

        val hitBox = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#E6FFFFFF"))
            setPadding(8, 8, 8, 8)
            visibility = View.GONE
        }
        val hitInner = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#EE111111"))
            setPadding(10, 10, 10, 10)
        }
        lastHitLabel = TextView(this).apply { text = "Ostatni grzyb:"; setTextColor(Color.WHITE); textSize = 12f }
        lastHitPreview = ImageView(this).apply { scaleType = ImageView.ScaleType.CENTER_CROP }
        hitInner.addView(lastHitLabel)
        hitInner.addView(lastHitPreview, LinearLayout.LayoutParams(260, 260))
        hitBox.addView(hitInner)

        val bottomPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#CC111111"))
            setPadding(36, 20, 36, 32)
        }

        saveTrainBtn = Button(this).apply {
            text = "ZAPISZ KADR DO TRENINGU (0)"
            setBackgroundColor(Color.parseColor("#1565C0"))
            setTextColor(Color.WHITE)
            setOnClickListener { saveTrainingFrame() }
        }

        infoText = TextView(this).apply { text = "Ładowanie modelu TURBO..."; setTextColor(Color.WHITE); textSize = 15f; setPadding(0, 14, 0, 8) }
        val seekBar = SeekBar(this).apply {
            max = 90; progress = 40
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(s: SeekBar?, p: Int, fromUser: Boolean) {
                    sensitivity = max(5, p)
                    threshold = (100 - sensitivity) / 100f
                    infoText.text = "Czułość: $sensitivity% (min. pewność: ${(threshold * 100).toInt()}%)"
                }
                override fun onStartTrackingTouch(s: SeekBar?) {}
                override fun onStopTrackingTouch(s: SeekBar?) {}
            })
        }

        bottomPanel.addView(saveTrainBtn)
        bottomPanel.addView(infoText)
        bottomPanel.addView(seekBar)

        root.addView(previewView, FrameLayout.LayoutParams(-1, -1))
        root.addView(overlayView, FrameLayout.LayoutParams(-1, -1))
        root.addView(hitBox, FrameLayout.LayoutParams(-2, -2, Gravity.TOP or Gravity.END).apply { setMargins(0, 64, 24, 0) })
        root.addView(bottomPanel, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))
        setContentView(root)
        lastHitPreview.tag = hitBox

        executor.execute {
            try {
                ortEnv = OrtEnvironment.getEnvironment()
                val opts = OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(4)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    try { addXnnpack(mapOf("intra_op_num_threads" to "4")) } catch (_: Exception) {}
                }
                val modelBytes = assets.open("Grzyby2_mobile.onnx").readBytes()
                ortSession = ortEnv?.createSession(modelBytes, opts)
                runOnUiThread { infoText.text = "Model TURBO gotowy! Czułość: $sensitivity%" }
            } catch (e: Exception) {
                runOnUiThread { infoText.text = "Błąd: ${e.message}" }
            }
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera()
        else ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 10)
    }

    override fun onDestroy() {
        super.onDestroy()
        toneGen?.release()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) startCamera()
    }

    @androidx.annotation.OptIn(androidx.camera.camera2.interop.ExperimentalCamera2Interop::class)
    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val previewBuilder = Preview.Builder()
            try {
                Camera2Interop.Extender(previewBuilder).setCaptureRequestOption(
                    CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                    CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_ON
                )
            } catch (_: Exception) {}
            val preview = previewBuilder.build().also { it.setSurfaceProvider(previewView.surfaceProvider) }

            @Suppress("DEPRECATION")
            val analyzer = ImageAnalysis.Builder()
                .setTargetResolution(Size(480, 640))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { it.setAnalyzer(executor) { image -> analyzeFrame(image) } }

            cameraProvider.unbindAll()
            cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analyzer)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun vibratePhone(ms: Long) {
        try {
            val vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                (getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager).defaultVibrator
            } else {
                @Suppress("DEPRECATION") getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                vibrator.vibrate(VibrationEffect.createOneShot(ms, VibrationEffect.DEFAULT_AMPLITUDE))
            }
        } catch (_: Exception) {}
    }

    private fun saveTrainingFrame() {
val bmp = latestFrameBitmap ?: return
vibratePhone(70L)
executor.execute {
try {
val name = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())
val cv = ContentValues().apply {
put(MediaStore.MediaColumns.DISPLAY_NAME, "Trening_$name.jpg")
put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/GrzybiarzAI_Trening")
put(MediaStore.Images.Media.IS_PENDING, 1)
}
}
contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv)?.let { uri ->
contentResolver.openOutputStream(uri)?.use { out -> bmp.compress(Bitmap.CompressFormat.JPEG, 92, out) }
if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
cv.clear(); cv.put(MediaStore.Images.Media.IS_PENDING, 0)
contentResolver.update(uri, cv, null, null)
}
savedCount++
runOnUiThread {
saveTrainBtn.text = "ZAPISZ KADR DO TRENINGU ($savedCount)"
Toast.makeText(this, "Zapisano zdjęcie treningowe #$savedCount", Toast.LENGTH_SHORT).show()
}
}
} catch (_: Exception) {}
}
}
private fun updateHitPreviewAndAlert(frameBmp: Bitmap, detections: List<Detection>) {
val now = System.currentTimeMillis()
if (now - lastAlertTime >= 1500L) {
lastAlertTime = now
val hasEdible = detections.any { d: Detection -> d.label == "jadalny" }
try {
if (hasEdible) toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP2, 200)
else toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP, 100)
} catch (_: Exception) {}
vibratePhone(if (hasEdible) 220L else 90L)
}
val annotated = frameBmp.copy(Bitmap.Config.ARGB_8888, true)
val canvas = Canvas(annotated)
val pBox = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 8f }
val pText = Paint().apply { color = Color.WHITE; textSize = 32f; isFakeBoldText = true }
val pBg = Paint().apply { style = Paint.Style.FILL }
for (d in detections) {
pBox.color = d.color; pBg.color = d.color
val l = d.rect.left * annotated.width; val t = d.rect.top * annotated.height
val r = d.rect.right * annotated.width; val b = d.rect.bottom * annotated.height
canvas.drawRect(l, t, r, b, pBox)
val txt = "${d.label} ${(d.score * 100).toInt()}%"
val tw = pText.measureText(txt)
canvas.drawRect(l, max(0f, t - 42f), l + tw + 16f, t, pBg)
canvas.drawText(txt, l + 8f, max(30f, t - 10f), pText)
}
      val topDet = detections.maxByOrNull { d: Detection -> d.score }
        runOnUiThread {
            (lastHitPreview.tag as? View)?.visibility = View.VISIBLE
            lastHitPreview.setImageBitmap(annotated)
            lastHitLabel.text = "Ostatni: ${topDet?.label ?: ""} ${(topDet?.score?.times(100))?.toInt() ?: 0}%"
        }
    }

    private fun analyzeFrame(image: ImageProxy) {
        val session = ortSession ?: run { image.close(); return }
        val env = ortEnv ?: run { image.close(); return }
        try {
            val bmp = image.toBitmap()
            val matrix = Matrix().apply { postRotate(image.imageInfo.rotationDegrees.toFloat()) }
            val rotated = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
            latestFrameBitmap = rotated
            val rotW = rotated.width
            val rotH = rotated.height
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

            @Suppress("UNCHECKED_CAST")
            val boxesRaw = (results[0].value as Array<Array<FloatArray>>)[0]
            @Suppress("UNCHECKED_CAST")
            val logitsRaw = (results[1].value as Array<Array<FloatArray>>)[0]
            val found = mutableListOf<Detection>()

            for (i in boxesRaw.indices) {
                var bestIdx = 0
                var bestProb = 0f
                for (c in 1 until min(logitsRaw[i].size, classes.size)) {
                    val prob = 1f / (1f + exp(-logitsRaw[i][c]))
                    if (prob > bestProb) { bestProb = prob; bestIdx = c }
                }
                if (bestProb >= threshold && bestIdx > 0) {
                    val cx = boxesRaw[i][0]
                    val cy = boxesRaw[i][1]
                    val w = boxesRaw[i][2]
                    val h = boxesRaw[i][3]
                    if (w in 0.04f..0.52f && h in 0.04f..0.52f) {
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
            }
            tensor.close()
            results.close()

            if (found.isNotEmpty()) updateHitPreviewAndAlert(rotated, found)

            val now = System.currentTimeMillis()
            val toDraw = if (found.isNotEmpty()) {
                lastDetections = found
                lastDetectionTime = now
                found
            } else if (now - lastDetectionTime < 350L) {
                lastDetections
            } else {
                emptyList()
            }

            runOnUiThread {
                overlayView.imageWidth = rotW
                overlayView.imageHeight = rotH
                overlayView.detections = toDraw
                overlayView.invalidate()
            }
        } catch (_: Exception) {
        } finally {
            image.close()
        }
    }
}
