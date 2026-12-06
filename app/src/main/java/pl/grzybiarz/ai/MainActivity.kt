package pl.grzybiarz.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.Manifest
import android.content.ContentValues
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.*
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.MediaStore
import android.util.AttributeSet
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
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
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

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
    private lateinit var timelapseBtn: Button
    private lateinit var lastHitPreview: ImageView
    private lateinit var lastHitLabel: TextView

    private var sensitivity = 35
    private var threshold = 0.65f

    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private val executor = Executors.newSingleThreadExecutor()
    private val classes = listOf("tlo", "jadalny", "nieznany_grzyb", "trujacy")

    private var prevFrameDetections: List<Detection> = emptyList()
    private var lastConfirmedDetections: List<Detection> = emptyList()
    private var lastConfirmedTime: Long = 0L

    private var lastAlertTime: Long = 0L
    private var toneGen: ToneGenerator? = null

    private var imageCapture: ImageCapture? = null
    private var isTimelapseOn = false
    private var photoCount = 0
    private val timelapseHandler = Handler(Looper.getMainLooper())
    private val timelapseRunnable = object : Runnable {
        override fun run() {
            if (isTimelapseOn) {
                takeTimelapsePhoto()
                timelapseHandler.postDelayed(this, 2000L)
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        try {
            toneGen = ToneGenerator(AudioManager.STREAM_NOTIFICATION, 95)
        } catch (_: Exception) {}

        val root = FrameLayout(this)
        previewView = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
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
        lastHitLabel = TextView(this).apply {
            text = "Ostatni grzyb:"
            setTextColor(Color.WHITE)
            textSize = 12f
        }
        lastHitPreview = ImageView(this).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
        }
        hitInner.addView(lastHitLabel)
        hitInner.addView(lastHitPreview, LinearLayout.LayoutParams(260, 260))
        hitBox.addView(hitInner)

        val bottomPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#CC111111"))
            setPadding(36, 20, 36, 32)
        }

        timelapseBtn = Button(this).apply {
            text = "TIMELAPSE (co 2s): WYŁ"
            setBackgroundColor(Color.parseColor("#37474F"))
            setTextColor(Color.WHITE)
            setOnClickListener {
                isTimelapseOn = !isTimelapseOn
                if (isTimelapseOn) {
                    text = "TIMELAPSE (co 2s): WŁ | Zapisano: $photoCount"
                    setBackgroundColor(Color.parseColor("#2E7D32"))
                    timelapseHandler.post(timelapseRunnable)
                } else {
                    text = "TIMELAPSE (co 2s): WYŁ | Zapisano: $photoCount"
                    setBackgroundColor(Color.parseColor("#37474F"))
                    timelapseHandler.removeCallbacks(timelapseRunnable)
                }
            }
        }

        infoText = TextView(this).apply {
            text = "Ładowanie modelu AI..."
            setTextColor(Color.WHITE)
            textSize = 15f
            setPadding(0, 14, 0, 8)
        }

        val seekBar = SeekBar(this).apply {
            max = 90
            progress = 35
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

        bottomPanel.addView(timelapseBtn)
        bottomPanel.addView(infoText)
        bottomPanel.addView(seekBar)

        root.addView(previewView, FrameLayout.LayoutParams(-1, -1))
        root.addView(overlayView, FrameLayout.LayoutParams(-1, -1))
        val hitParams = FrameLayout.LayoutParams(-2, -2, Gravity.TOP or Gravity.END).apply {
            setMargins(0, 64, 24, 0)
        }
        root.addView(hitBox, hitParams)
        root.addView(bottomPanel, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))
        setContentView(root)

        lastHitPreview.tag = hitBox

        executor.execute {
            try {
                ortEnv = OrtEnvironment.getEnvironment()
                val modelBytes = assets.open("Grzyby2_mobile.onnx").readBytes()
                ortSession = ortEnv?.createSession(modelBytes, OrtSession.SessionOptions())
                runOnUiThread {
                    infoText.text = "Model gotowy! Czułość: $sensitivity% (min. pewność: ${(threshold * 100).toInt()}%)"
                }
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

    override fun onDestroy() {
        super.onDestroy()
        isTimelapseOn = false
        timelapseHandler.removeCallbacks(timelapseRunnable)
        toneGen?.release()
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
            val previewBuilder = Preview.Builder()
            try {
                previewBuilder.setPreviewStabilizationEnabled(true)
            } catch (_: Exception) {}
