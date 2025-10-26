#!/usr/bin/env python3
"""
Audio Transcription CLI using faster_whisper

This script transcribes audio from either:
1. A YouTube URL (downloads audio using yt-dlp)
2. A local MP3 file path

Uses the faster_whisper package for transcription.
The transcript is saved to the subtitles/ directory.

Usage:
    python faster_whisper_transcribe.py <YOUTUBE_URL>
    python faster_whisper_transcribe.py <PATH_TO_MP3>
"""

import argparse
import os
import sys
import tempfile
import re
from pathlib import Path

import yt_dlp
from faster_whisper import WhisperModel


def sanitize_filename(filename):
    """
    Sanitize a string to be safe for use as a filename.

    Args:
        filename (str): The string to sanitize

    Returns:
        str: A sanitized version safe for filenames
    """
    # Remove or replace characters that are problematic in filenames
    filename = re.sub(r'[<>:"/\\|?*]', "", filename)
    filename = filename.replace(" ", "_")
    # Limit length to avoid filesystem issues
    return filename[:100]


def download_audio(youtube_url, temp_dir):
    """
    Download audio from a YouTube URL to a temporary directory.

    Args:
        youtube_url (str): The YouTube URL to download from
        temp_dir (str): Path to the temporary directory for download

    Returns:
        tuple: (audio_file_path, video_title, video_id)

    Raises:
        Exception: If download fails
    """
    # Configure yt-dlp options for audio extraction
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(temp_dir, "%(id)s.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
        "no_warnings": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # Extract video info without downloading
            info = ydl.extract_info(youtube_url, download=False)
            video_title = info.get("title", "Unknown")
            video_id = info.get("id", "unknown")

            # Download the audio
            ydl.download([youtube_url])

            # Find the downloaded file
            audio_file = os.path.join(temp_dir, f"{video_id}.mp3")
            if not os.path.exists(audio_file):
                # Try with different extension if mp3 wasn't created
                for ext in ["webm", "m4a", "wav"]:
                    alt_file = os.path.join(temp_dir, f"{video_id}.{ext}")
                    if os.path.exists(alt_file):
                        audio_file = alt_file
                        break

            if not os.path.exists(audio_file):
                raise Exception(
                    f"Could not find downloaded audio file for video {video_id}"
                )

            return audio_file, video_title, video_id

    except Exception as e:
        raise Exception(f"Failed to download audio: {str(e)}")


def transcribe_audio(audio_file_path, device="cpu"):
    """
    Transcribe audio using the faster_whisper package.

    Args:
        audio_file_path (str): Path to the audio file to transcribe
        device (str): Device to use for transcription (cpu, cuda, mps)

    Returns:
        str: The transcribed text

    Raises:
        Exception: If transcription fails
    """
    try:
        # Initialize the WhisperModel with the specified model
        # Using "small" model which is more likely to be available
        model = WhisperModel(
            "small",
            device=device,
            compute_type="default",  # Use default compute type for compatibility
        )

        # Transcribe the audio file
        segments, info = model.transcribe(
            audio_file_path,
            beam_size=1,  # Use beam size of 1 for faster processing
            language="en",  # Specify English language since we're using an English model
        )

        # Combine all segments into a single transcript
        transcript = ""
        for segment in segments:
            transcript += segment.text + " "

        return transcript.strip()

    except Exception as e:
        raise Exception(f"Failed to transcribe audio: {str(e)}")


def is_youtube_url(input_string):
    """
    Check if the input string is a YouTube URL.

    Args:
        input_string (str): The string to check

    Returns:
        bool: True if it's a YouTube URL, False otherwise
    """
    youtube_patterns = [
        r"(https?://)?(www\.)?(youtube\.com|youtu\.be)/",
        r"youtube\.com/watch\?v=",
        r"youtu\.be/",
    ]
    return any(re.search(pattern, input_string) for pattern in youtube_patterns)


def save_transcript(transcript, video_title, video_id):
    """
    Save the transcript to the subtitles directory.

    Args:
        transcript (str): The transcribed text
        video_title (str): The title of the video
        video_id (str): The YouTube video ID

    Returns:
        str: Path to the saved transcript file
    """
    # Ensure subtitles directory exists
    subtitles_dir = Path("subtitles")
    subtitles_dir.mkdir(exist_ok=True)

    # Create a safe filename
    safe_title = sanitize_filename(video_title)
    filename = f"{video_id}_{safe_title}.txt"
    transcript_path = subtitles_dir / filename

    # Write the transcript to file
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(f"Title: {video_title}\n")
        f.write(f"Video ID: {video_id}\n")
        f.write(f"URL: https://www.youtube.com/watch?v={video_id}\n\n")
        f.write("Transcript:\n")
        f.write(transcript)

    return str(transcript_path)


def save_transcript_from_file(transcript, file_path):
    """
    Save the transcript from a local file to the subtitles directory.

    Args:
        transcript (str): The transcribed text
        file_path (str): Path to the original audio file

    Returns:
        str: Path to the saved transcript file
    """
    # Ensure subtitles directory exists
    subtitles_dir = Path("subtitles")
    subtitles_dir.mkdir(exist_ok=True)

    # Extract filename without extension
    file_name = Path(file_path).stem
    safe_name = sanitize_filename(file_name)
    filename = f"{safe_name}_transcript.txt"
    transcript_path = subtitles_dir / filename

    # Write the transcript to file
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(f"Source File: {file_path}\n\n")
        f.write("Transcript:\n")
        f.write(transcript)

    return str(transcript_path)


def main():
    """Main function to orchestrate the download and transcription process."""
    parser = argparse.ArgumentParser(
        description="Transcribe audio from YouTube URL or local MP3 file using faster_whisper"
    )
    parser.add_argument(
        "input",
        help="YouTube URL or path to local MP3 file to transcribe"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Device to use for transcription (default: cpu)",
    )

    args = parser.parse_args()

    try:
        # Detect if input is a YouTube URL or a file path
        if is_youtube_url(args.input):
            # YouTube URL workflow
            with tempfile.TemporaryDirectory() as temp_dir:
                print(f"Downloading audio from: {args.input}")
                audio_file, video_title, video_id = download_audio(args.input, temp_dir)
                print(f"Downloaded: {video_title} (ID: {video_id})")

                print("Transcribing audio...")
                transcript = transcribe_audio(audio_file, args.device)

                transcript_path = save_transcript(transcript, video_title, video_id)
                print(f"Transcript saved to: {transcript_path}")
        else:
            # Local file workflow
            if not os.path.exists(args.input):
                raise Exception(f"File not found: {args.input}")

            if not args.input.lower().endswith(('.mp3', '.wav', '.m4a', '.webm', '.flac', '.ogg')):
                print("Warning: File doesn't have a common audio extension. Attempting to transcribe anyway...")

            print(f"Transcribing local file: {args.input}")
            transcript = transcribe_audio(args.input, args.device)

            transcript_path = save_transcript_from_file(transcript, args.input)
            print(f"Transcript saved to: {transcript_path}")

    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
