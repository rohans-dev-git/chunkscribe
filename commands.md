Check your file in 5 seconds
powershell
ffprobe -v error -show_entries format=duration -of default=nw=1 "C:\path\to\video.webm"

If it prints something like duration=1834.521000, the file will work. Just run:
powershell
python -m chunkscribe "C:\path\to\video.webm" --formats txt,srt
If it prints duration=N/A, the app will fail on this file for now.

Workaround for files that fail (until the MKV/WebM fix is built)

Copy just the audio into a new file (no re-encoding, takes seconds), then transcribe that:

powershell
ffmpeg -i "C:\path\to\video.webm" -vn -c:a copy "C:\path\to\video_audio.mka"

ffmpeg -i "C:\Users\Administrator\Desktop\yugamBackups\scaler notification system.webm" -vn -c:a copy "C:\Users\Administrator\Desktop\yugamBackups\video_audio.mka"


python -m chunkscribe "C:\Users\Administrator\Desktop\yugamBackups\video_audio.mka" --formats txt,srt

Single-Command Usage
powershell
cd C:\Users\Administrator\Desktop\projects\chunk-scribe
python -m chunkscribe "C:\path\to\recorded.webm" --formats txt,srt

.\bin\whisper\whisper-cli.exe --help
with the UI 
python -m ui