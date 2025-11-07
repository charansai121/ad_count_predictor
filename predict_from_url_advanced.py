# predict_from_url_advanced.py

import joblib
import pandas as pd
from pytube import YouTube
import os

# --- NEW: Function to handle the authentication flow ---
def get_authenticated_yt_object(url):
    """
    Creates a YouTube object, using authentication if needed.
    This is necessary for age-restricted videos.
    """
    # These flags enable the OAuth login flow
    return YouTube(
        url,
        use_oauth=True,
        allow_oauth_cache=True
    )

def fetch_and_estimate_data(yt):
    """
    Fetches available data from an authenticated YouTube object and estimates the rest.
    This function now takes the 'yt' object as an argument.
    """
    try:
        # --- 1. Fetch available data ---
        views = yt.views
        duration = yt.length
        publish_date = yt.publish_date

        # --- 2. Estimate unavailable data ---
        like_ratio = 0.04
        dislike_to_like_ratio = 0.05
        comment_ratio = 0.005

        estimated_likes = int(views * like_ratio)
        estimated_dislikes = int(estimated_likes * dislike_to_like_ratio)
        estimated_comments = int(views * comment_ratio)
        
        # --- 3. Prepare all data in a dictionary ---
        video_data = {
            'title': yt.title,
            'author': yt.author,
            'views': views,
            'duration_seconds': duration,
            'publish_date': publish_date,
            'likes': estimated_likes,
            'dislikes': estimated_dislikes,
            'comment_count': estimated_comments
        }
        return video_data

    except Exception as e:
        print(f"An error occurred while fetching video data: {e}")
        return None

def main():
    """Main function to run the interactive prediction from a URL."""
    
    model_file = 'ad_predictor_data.pkl'
    if not os.path.exists(model_file):
        print(f"Model file '{model_file}' not found! Please run 'train_model.py' first.")
        return
        
    model_data = joblib.load(model_file)
    model = model_data['model']
    model_columns = model_data['columns']

    print("--- YouTube Ad Count Predictor (Advanced: Handles Login for Age-Restricted Videos) ---")
    
    video_url = input("Enter the YouTube video URL: ")
    
    # --- NEW: Authenticated object creation ---
    print("Attempting to access video... You may be prompted to log in.")
    try:
        yt = get_authenticated_yt_object(video_url)
        data = fetch_and_estimate_data(yt)
    except Exception as e:
        print(f"Failed to process video. Error: {e}")
        return
    
    if data is None:
        return
        
    print("\n--- Fetched Video Data ---")
    print(f"Title: {data['title']}")
    # ... (The rest of the script is identical to the previous URL script) ...
    print(f"Channel: {data['author']}")
    print(f"Views: {data['views']:,}")
    print(f"Duration: {data['duration_seconds']/60:.2f} minutes")
    print("----------------------------")
    print(f"Estimated Likes: {data['likes']:,} (based on view count)")
    print(f"Estimated Dislikes: {data['dislikes']:,} (based on estimated likes)")
    print(f"Estimated Comments: {data['comment_count']:,} (based on view count)")
    print("----------------------------")
    
    categories = {
        1: "Film & Animation", 2: "Autos & Vehicles", 10: "Music", 15: "Pets & Animals", 
        17: "Sports", 19: "Travel & Events", 20: "Gaming", 22: "People & Blogs", 
        23: "Comedy", 24: "Entertainment", 25: "News & Politics", 26: "Howto & Style", 
        27: "Education", 28: "Science & Technology", 29: "Nonprofits & Activism"
    }
    
    print("\nPlease select the video category:")
    for cid, name in categories.items():
        print(f"  {cid}: {name}")
    category_id = int(input("Enter the category number: "))

    input_data = {col: 0 for col in model_columns}
    input_data['views'] = data['views']
    input_data['likes'] = data['likes']
    input_data['dislikes'] = data['dislikes']
    input_data['comment_count'] = data['comment_count']
    input_data['duration_seconds'] = data['duration_seconds']
    input_data['likes_per_view'] = data['likes'] / data['views'] if data['views'] > 0 else 0
    input_data['comments_per_view'] = data['comment_count'] / data['views'] if data['views'] > 0 else 0
    input_data['publish_day_of_week'] = data['publish_date'].weekday()
    input_data['publish_hour'] = data['publish_date'].hour
    
    category_column_name = f'cat_{category_id}'
    if category_column_name in input_data:
        input_data[category_column_name] = 1
    else:
        print(f"Warning: Category ID {category_id} was not in the original training data.")

    prediction_df = pd.DataFrame([input_data], columns=model_columns)
    predicted_count = model.predict(prediction_df)

    print("\n--- Prediction Result ---")
    print(f"Based on the video's data, the predicted number of ads is: {predicted_count[0]:.0f}")

if __name__ == "__main__":
    main()