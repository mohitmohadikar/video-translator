import os
import math
import numpy as np
from flask import Flask, render_template, request
from moviepy.editor import VideoFileClip, ImageClip, AudioFileClip, CompositeVideoClip
from PIL import Image, ImageDraw, ImageFont
from googletrans import Translator
from gtts import gTTS
import whisper

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'static/output'

# -------------- Helper Functions ----------------

def transcribe_audio(video_path):
    """Transcribe video using Whisper"""
    model = whisper.load_model("small")
    result = model.transcribe(video_path)
    subs = [(seg["start"], seg["end"], seg["text"].strip()) for seg in result["segments"]]
    return subs


def translate_subtitles(subs, lang):
    """Translate subtitles to target language"""
    translator = Translator()
    translated = []
    for s, e, t in subs:
        try:
            translated_text = translator.translate(t, dest=lang).text
            translated.append((s, e, translated_text))
        except Exception as ex:
            print(f"⚠️ Translation failed for: {t[:30]}... — {ex}")
    return translated


def generate_voice(subs, lang, out_path):
    """Generate dubbed audio using gTTS"""
    text = " ".join([t for _, _, t in subs])
    try:
        tts = gTTS(text=text, lang=lang)
        tts.save(out_path)
    except Exception as e:
        print(f"⚠️ Voice synthesis failed: {e}")
    return out_path


def create_subtitled_video(input_video, subs, output_path, dubbed_audio_path=None):
    """Overlay subtitles & optionally dubbed audio"""
    try:
        video = VideoFileClip(input_video)
    except Exception as e:
        print(f"❌ Could not load video: {e}")
        return None

    font_path = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
    try:
        font = ImageFont.truetype(font_path, 36)
    except:
        font = ImageFont.load_default()

    subtitle_clips = []

    for start, end, text in subs:
        # Validate times
        if start is None or end is None or not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            print(f"⚠️ Skipping invalid timestamp: start={start}, end={end}")
            continue
        if math.isnan(start) or math.isnan(end):
            continue

        duration = max(end - start, 0.5)  # minimum visible duration

        try:
            # Create subtitle background image
            img = Image.new("RGBA", (video.w, 120), (0, 0, 0, 150))
            draw = ImageDraw.Draw(img)
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text(((video.w - text_w) / 2, (120 - text_h) / 2),
                      text, font=font, fill=(255, 255, 255, 255))
            frame = np.array(img)

            subtitle_clip = (ImageClip(frame)
                             .set_start(float(start))
                             .set_duration(duration)
                             .set_position(("center", "bottom")))
            subtitle_clips.append(subtitle_clip)
        except Exception as e:
            print(f"⚠️ Subtitle render error: {e}")

    final = CompositeVideoClip([video, *subtitle_clips])

    # Add dubbed audio if available
    if dubbed_audio_path and os.path.exists(dubbed_audio_path):
        try:
            dubbed_audio = AudioFileClip(dubbed_audio_path).set_duration(video.duration)
            final = final.set_audio(dubbed_audio)
        except Exception as e:
            print(f"⚠️ Dubbed audio load error: {e}")

    try:
        final.write_videofile(
            output_path,
            codec="libx264",
            audio_codec="aac",
            temp_audiofile="temp-audio.m4a",
            remove_temp=True,
            threads=4,
            verbose=False,
            logger=None
        )
        return output_path
    except Exception as e:
        print(f"❌ Error writing video: {e}")
        return None


# -------------------- Routes --------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        video = request.files["video"]
        lang = request.form["language"]

        os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
        os.makedirs(app.config["OUTPUT_FOLDER"], exist_ok=True)

        input_path = os.path.join(app.config["UPLOAD_FOLDER"], video.filename)
        video.save(input_path)

        subs = transcribe_audio(input_path)
        translated_subs = translate_subtitles(subs, lang)

        dubbed_audio_path = os.path.join(app.config["OUTPUT_FOLDER"], f"dubbed_{lang}.mp3")
        generate_voice(translated_subs, lang, dubbed_audio_path)

        output_path = os.path.join(app.config["OUTPUT_FOLDER"], f"output_{lang}.mp4")
        create_subtitled_video(input_path, translated_subs, output_path, dubbed_audio_path)

        return render_template("index.html", output_video=f"output_{lang}.mp4")

    return render_template("index.html", output_video=None)


if __name__ == "__main__":
    app.run(debug=True)
