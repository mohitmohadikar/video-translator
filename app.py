import math
import os
import textwrap
import uuid
from functools import lru_cache

import numpy as np
from flask import Flask, render_template, request, send_from_directory
from googletrans import Translator
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFont
from werkzeug.utils import secure_filename
import whisper

try:
    from moviepy import VideoFileClip, ImageClip, AudioFileClip, CompositeVideoClip, CompositeAudioClip
except ImportError:
    from moviepy.editor import VideoFileClip, ImageClip, AudioFileClip, CompositeVideoClip, CompositeAudioClip


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["OUTPUT_FOLDER"] = "static/output"

SUPPORTED_LANGUAGES = {
    "Arabic": "ar",
    "Bengali": "bn",
    "English": "en",
    "French": "fr",
    "German": "de",
    "Hindi": "hi",
    "Italian": "it",
    "Japanese": "ja",
    "Korean": "ko",
    "Portuguese": "pt",
    "Russian": "ru",
    "Spanish": "es",
    "Turkish": "tr",
}

ALLOWED_EXTENSIONS = {"mp4", "mov", "mkv", "webm", "avi"}
DEFAULT_LANGUAGE = "es"
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "small")


def ensure_directories():
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["OUTPUT_FOLDER"], exist_ok=True)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def call_clip_method(clip, *method_names_and_value):
    """Call the first supported MoviePy method name on a clip."""
    *method_names, value = method_names_and_value
    for method_name in method_names:
        method = getattr(clip, method_name, None)
        if method is not None:
            return method(value)
    raise AttributeError(f"No supported MoviePy method found for {method_names}")


def load_font(size):
    font_candidates = [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "DejaVuSans.ttf",
    ]
    for font_path in font_candidates:
        try:
            return ImageFont.truetype(font_path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def wrap_subtitle_text(text, video_width):
    max_chars = max(22, min(60, video_width // 22))
    return textwrap.fill(text, width=max_chars)


@lru_cache(maxsize=1)
def get_whisper_model():
    return whisper.load_model(WHISPER_MODEL_SIZE)


def transcribe_audio(video_path):
    """Transcribe video using Whisper."""
    model = get_whisper_model()
    result = model.transcribe(video_path)
    return [(seg["start"], seg["end"], seg["text"].strip()) for seg in result["segments"]]


def translate_subtitles(subs, lang):
    """Translate subtitles to target language."""
    translator = Translator()
    translated = []
    for start, end, text in subs:
        try:
            translated_text = translator.translate(text, dest=lang).text
            translated.append((start, end, translated_text))
        except Exception as ex:
            print(f"⚠️ Translation failed for: {text[:30]}... — {ex}")
    return translated


def format_timestamp_srt(seconds):
    millis = int((seconds % 1) * 1000)
    seconds = int(seconds)
    mins, secs = divmod(seconds, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def format_timestamp_vtt(seconds):
    millis = int((seconds % 1) * 1000)
    seconds = int(seconds)
    mins, secs = divmod(seconds, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{millis:03d}"


def generate_srt(subs, out_path):
    """Write subtitles to an .srt file."""
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            for idx, (start, end, text) in enumerate(subs, 1):
                start_ts = format_timestamp_srt(max(0.0, float(start)))
                end_ts = format_timestamp_srt(max(float(start) + 0.1, float(end)))
                f.write(f"{idx}\n{start_ts} --> {end_ts}\n{text.strip()}\n\n")
        return out_path
    except Exception as e:
        print(f"⚠️ SRT generation failed: {e}")
        return None


def generate_vtt(subs, out_path):
    """Write subtitles to a WebVTT .vtt file."""
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("WEBVTT\n\n")
            for idx, (start, end, text) in enumerate(subs, 1):
                start_ts = format_timestamp_vtt(max(0.0, float(start)))
                end_ts = format_timestamp_vtt(max(float(start) + 0.1, float(end)))
                f.write(f"{idx}\n{start_ts} --> {end_ts}\n{text.strip()}\n\n")
        return out_path
    except Exception as e:
        print(f"⚠️ VTT generation failed: {e}")
        return None


def generate_time_aligned_audio(subs, lang, out_path, video_duration=None):
    """Generate speech clips placed at exact segment timestamps for synchronized dubbing."""
    segment_clips = []
    temp_files = []
    try:
        for idx, (start, end, text) in enumerate(subs):
            clean_text = text.strip()
            if not clean_text or start is None:
                continue

            seg_file = f"{out_path}_seg_{idx}.mp3"
            try:
                tts = gTTS(text=clean_text, lang=lang)
                tts.save(seg_file)
                temp_files.append(seg_file)

                audio_clip = AudioFileClip(seg_file)
                audio_clip = call_clip_method(audio_clip, "with_start", "set_start", float(start))
                segment_clips.append(audio_clip)
            except Exception as ex:
                print(f"⚠️ Segment TTS failed for '{clean_text[:20]}...': {ex}")

        if not segment_clips:
            return generate_voice(subs, lang, out_path)

        composite = CompositeAudioClip(segment_clips)
        if video_duration:
            composite = call_clip_method(composite, "with_duration", "set_duration", float(video_duration))

        composite.write_audiofile(out_path, verbose=False, logger=None)
        composite.close()
        return out_path
    except Exception as e:
        print(f"⚠️ Time-aligned voice synthesis fallback to single track: {e}")
        return generate_voice(subs, lang, out_path)
    finally:
        for clip in segment_clips:
            try:
                clip.close()
            except Exception:
                pass
        for temp_file in temp_files:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except Exception:
                pass


def generate_voice(subs, lang, out_path):
    """Generate dubbed audio using gTTS."""
    text = " ".join([t for _, _, t in subs]).strip()
    if not text:
        return None

    try:
        tts = gTTS(text=text, lang=lang)
        tts.save(out_path)
        return out_path
    except Exception as e:
        print(f"⚠️ Voice synthesis failed: {e}")
        return None


def build_subtitle_clip(video_width, start, end, text):
    wrapped_text = wrap_subtitle_text(text, video_width)
    font = load_font(36)

    dummy = Image.new("RGBA", (video_width, 1), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.multiline_textbbox((0, 0), wrapped_text, font=font, spacing=6, align="center")
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    box_h = max(120, text_h + 52)
    img = Image.new("RGBA", (video_width, box_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        (24, 12, video_width - 24, box_h - 12),
        radius=22,
        fill=(10, 15, 25, 190),
    )
    draw.multiline_text(
        ((video_width - text_w) / 2, (box_h - text_h) / 2 - 2),
        wrapped_text,
        font=font,
        fill=(255, 255, 255, 255),
        spacing=6,
        align="center",
    )

    frame = np.array(img)
    subtitle_clip = ImageClip(frame)
    subtitle_clip = call_clip_method(subtitle_clip, "with_start", "set_start", float(start))
    subtitle_clip = call_clip_method(subtitle_clip, "with_duration", "set_duration", max(end - start, 0.5))
    subtitle_clip = call_clip_method(subtitle_clip, "with_position", "set_position", ("center", "bottom"))
    return subtitle_clip


def create_subtitled_video(input_video, subs, output_path, dubbed_audio_path=None, temp_audiofile=None, enable_ducking=True):
    """Overlay subtitles and optionally dubbed audio with background audio ducking."""
    video = None
    dubbed_audio = None
    ducked_audio = None
    combined_audio = None
    subtitle_clips = []
    final = None

    try:
        video = VideoFileClip(input_video)
    except Exception as e:
        print(f"❌ Could not load video: {e}")
        return None

    try:
        for start, end, text in subs:
            if start is None or end is None:
                print(f"⚠️ Skipping invalid timestamp: start={start}, end={end}")
                continue
            if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
                print(f"⚠️ Skipping non-numeric timestamp: start={start}, end={end}")
                continue
            if math.isnan(start) or math.isnan(end) or end <= start:
                continue

            try:
                subtitle_clips.append(build_subtitle_clip(video.w, start, end, text))
            except Exception as e:
                print(f"⚠️ Subtitle render error: {e}")

        final = CompositeVideoClip([video, *subtitle_clips])

        if dubbed_audio_path and os.path.exists(dubbed_audio_path):
            try:
                dubbed_audio = AudioFileClip(dubbed_audio_path)
                dubbed_audio = call_clip_method(dubbed_audio, "with_duration", "set_duration", video.duration)

                if enable_ducking and video.audio is not None:
                    try:
                        ducked_audio = call_clip_method(video.audio, "with_volume_scaled", "volumex", "multiply_volume", 0.15)
                        combined_audio = CompositeAudioClip([ducked_audio, dubbed_audio])
                        final = call_clip_method(final, "with_audio", "set_audio", combined_audio)
                    except Exception as dex:
                        print(f"⚠️ Ducking mix failed, falling back to direct dubbed audio: {dex}")
                        final = call_clip_method(final, "with_audio", "set_audio", dubbed_audio)
                else:
                    final = call_clip_method(final, "with_audio", "set_audio", dubbed_audio)
            except Exception as e:
                print(f"⚠️ Dubbed audio load error: {e}")

        write_kwargs = dict(
            codec="libx264",
            audio_codec="aac",
            remove_temp=True,
            threads=4,
            verbose=False,
            logger=None,
        )
        if temp_audiofile:
            write_kwargs["temp_audiofile"] = temp_audiofile

        final.write_videofile(output_path, **write_kwargs)
        return output_path
    except Exception as e:
        print(f"❌ Error writing video: {e}")
        return None
    finally:
        for clip in subtitle_clips:
            try:
                clip.close()
            except Exception:
                pass
        if combined_audio is not None:
            try:
                combined_audio.close()
            except Exception:
                pass
        if ducked_audio is not None:
            try:
                ducked_audio.close()
            except Exception:
                pass
        if dubbed_audio is not None:
            try:
                dubbed_audio.close()
            except Exception:
                pass
        if video is not None:
            try:
                video.close()
            except Exception:
                pass
        if final is not None:
            try:
                final.close()
            except Exception:
                pass


@app.route("/output/<path:filename>")
def output_file(filename):
    return send_from_directory(app.config["OUTPUT_FOLDER"], filename)


@app.route("/", methods=["GET", "POST"])
def index():
    ensure_directories()

    error = None
    output_video = None
    output_srt = None
    output_vtt = None
    selected_language = DEFAULT_LANGUAGE
    sync_timing = True
    enable_ducking = True

    if request.method == "POST":
        video = request.files.get("video")
        lang = request.form.get("language", DEFAULT_LANGUAGE).strip().lower()
        sync_timing = request.form.get("sync_timing") == "on" or request.form.get("sync_timing") == "true"
        enable_ducking = request.form.get("enable_ducking") == "on" or request.form.get("enable_ducking") == "true"
        selected_language = lang or DEFAULT_LANGUAGE

        if not video or not video.filename:
            error = "Please choose a video file before generating a translated version."
        elif not allowed_file(video.filename):
            error = "Unsupported file type. Please upload MP4, MOV, MKV, WEBM, or AVI."
        elif lang not in SUPPORTED_LANGUAGES.values():
            error = "Please select one of the supported target languages."
        else:
            try:
                job_id = uuid.uuid4().hex[:12]
                safe_name = secure_filename(video.filename) or f"upload_{job_id}"
                input_filename = f"{job_id}_{safe_name}"
                input_path = os.path.join(app.config["UPLOAD_FOLDER"], input_filename)
                video.save(input_path)

                subs = transcribe_audio(input_path)
                translated_subs = translate_subtitles(subs, lang)
                if not translated_subs:
                    raise RuntimeError("No translated subtitles were produced for this clip.")

                srt_filename = f"subtitles_{job_id}_{lang}.srt"
                srt_path = os.path.join(app.config["OUTPUT_FOLDER"], srt_filename)
                if generate_srt(translated_subs, srt_path):
                    output_srt = srt_filename

                vtt_filename = f"subtitles_{job_id}_{lang}.vtt"
                vtt_path = os.path.join(app.config["OUTPUT_FOLDER"], vtt_filename)
                if generate_vtt(translated_subs, vtt_path):
                    output_vtt = vtt_filename

                dubbed_audio_path = os.path.join(app.config["OUTPUT_FOLDER"], f"dubbed_{job_id}_{lang}.mp3")
                if sync_timing:
                    generate_time_aligned_audio(translated_subs, lang, dubbed_audio_path)
                else:
                    generate_voice(translated_subs, lang, dubbed_audio_path)

                output_video = f"output_{job_id}_{lang}.mp4"
                output_path = os.path.join(app.config["OUTPUT_FOLDER"], output_video)
                temp_audiofile = os.path.join(app.config["OUTPUT_FOLDER"], f"temp_{job_id}.m4a")

                rendered = create_subtitled_video(
                    input_path,
                    translated_subs,
                    output_path,
                    dubbed_audio_path=dubbed_audio_path,
                    temp_audiofile=temp_audiofile,
                    enable_ducking=enable_ducking,
                )

                if rendered is None:
                    output_video = None
                    error = "The video could not be rendered. Please try a shorter clip or a different file."
            except Exception as e:
                print(f"❌ Processing failed: {e}")
                output_video = None
                error = "Something went wrong while processing the video. Please try a shorter clip or a different file."

    return render_template(
        "index.html",
        output_video=output_video,
        output_srt=output_srt,
        output_vtt=output_vtt,
        error=error,
        languages=SUPPORTED_LANGUAGES,
        selected_language=selected_language,
        sync_timing=sync_timing,
        enable_ducking=enable_ducking,
    )


if __name__ == "__main__":
    app.run(debug=True)
