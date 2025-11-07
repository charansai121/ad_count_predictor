# test_pytube.py
from pytube import YouTube

# The URL you are trying to access
VIDEO_URL = "https://www.youtube.com/watch?v=_S-BW6qjAtM"

print("Attempting to connect to YouTube...")
print("If this is an age-restricted video, you may be prompted to log in.")

try:
    # Use the authentication flow
    yt = YouTube(
        VIDEO_URL,
        use_oauth=True,
        allow_oauth_cache=True
    )

    # Try to access a simple piece of data to confirm connection
    video_title = yt.title
    
    print("\n-------------------------------------")
    print("SUCCESS! Connection established.")
    print(f"Video Title: {video_title}")
    print("-------------------------------------")

except Exception as e:
    print("\n-------------------------------------")
    print(f"FAILED. An error occurred: {e}")
    print("-------------------------------------")
    print("This likely means the pytube library is still out of date.")
    print("Ensure you have run the clean re-installation steps correctly.")