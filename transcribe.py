#!/usr/bin/env python3
"""
YouTube Audio Transcription CLI

This script downloads audio from a YouTube URL using yt-dlp and transcribes it
using the insanely-fast-whisper CLI tool with the distil-whisper/distil-small.en model.
The transcript is saved to the subtitles/ directory.

Usage:
    python transcribe.py <YOUTUBE_URL>
"""

import argparse
import os
import sys
import tempfile
import re
import json
import subprocess
from pathlib import Path

import yt_dlp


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
    Transcribe audio using the insanely-fast-whisper CLI tool.

    Args:
        audio_file_path (str): Path to the audio file to transcribe
        device (str): Device to use for transcription (cpu, cuda, mps)

    Returns:
        str: The transcribed text

    Raises:
        Exception: If transcription fails
    """
    try:
        # Create a temporary output file for the transcription result
        with tempfile.NamedTemporaryFile(
            mode="w+", suffix=".json", delete=False
        ) as temp_output:
            output_path = temp_output.name

        # Prepare the command to run insanely-fast-whisper
        # For CPU device, we need to use "cpu" as the device ID
        device_id = "cpu" if device == "cpu" else device

        cmd = [
            "insanely-fast-whisper",
            "--file-name",
            audio_file_path,
            "--model-name",
            "openai/whisper-tiny.en",  # Use the already downloaded tiny model
            "--device-id",
            device_id,
            "--transcript-path",
            output_path,
            "--task",
            "transcribe",
        ]

        # Run the command
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)

        # Read the output JSON file
        with open(output_path, "r") as f:
            transcription_result = json.load(f)

        # Clean up the temporary file
        os.unlink(output_path)

        # Extract the text from the result
        # The output format may vary, so we'll handle different possible structures
        if isinstance(transcription_result, dict):
            if "text" in transcription_result:
                return transcription_result["text"]
            elif "chunks" in transcription_result:
                # If the result is in chunks format, combine all text
                text = ""
                for chunk in transcription_result["chunks"]:
                    if isinstance(chunk, dict) and "text" in chunk:
                        text += chunk["text"] + " "
                return text.strip()
            elif "segments" in transcription_result:
                # If the result is in segments format, combine all text
                text = ""
                for segment in transcription_result["segments"]:
                    if isinstance(segment, dict) and "text" in segment:
                        text += segment["text"] + " "
                return text.strip()

        # If we can't find the text in the expected format, return the string representation
        return str(transcription_result)

    except subprocess.CalledProcessError as e:
        raise Exception(f"Failed to run insanely-fast-whisper: {e.stderr}")
    except json.JSONDecodeError as e:
        raise Exception(f"Failed to parse transcription result: {str(e)}")
    except Exception as e:
        raise Exception(f"Failed to transcribe audio: {str(e)}")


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


def main():
    """Main function to orchestrate the download and transcription process."""
    parser = argparse.ArgumentParser(
        description="Download audio from YouTube and transcribe it using Insanely Fast Whisper"
    )
    parser.add_argument(
        "url", help="YouTube URL to transcribe or local audio file path"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Device to use for transcription (default: cpu)",
    )
    parser.add_argument(
        "--local-file",
        action="store_true",
        help="Treat the input as a local file path instead of a YouTube URL",
    )

    args = parser.parse_args()

    try:
        if args.local_file:
            # Use the local file directly
            audio_file = args.url
            video_title = os.path.basename(audio_file)
            video_id = os.path.splitext(video_title)[0]
            print(f"Using local file: {audio_file}")
        else:
            # Create a temporary directory for the audio file
            with tempfile.TemporaryDirectory() as temp_dir:
                print(f"Downloading audio from: {args.url}")
                audio_file, video_title, video_id = download_audio(args.url, temp_dir)
                print(f"Downloaded: {video_title} (ID: {video_id})")

        print("Transcribing audio...")
        transcript = transcribe_audio(audio_file, args.device)

        transcript_path = save_transcript(transcript, video_title, video_id)
        print(f"Transcript saved to: {transcript_path}")

    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
