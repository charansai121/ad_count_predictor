# predict_from_url.py

import joblib
import pandas as pd
from pytube import YouTube
import datetime

def fetch_and_estimate_data(url):
    """
    Fetches available data from a YouTube URL and estimates the rest.
    """
    try:
        yt = YouTube(url)
        
        # --- 1. Fetch available data ---
        views = yt.views
        duration = yt.length  # in seconds
        publish_date = yt.publish_date

        # --- 2. Estimate unavailable data (A necessary real-world approximation) ---
        # YouTube no longer provides like/dislike/comment counts easily via this library.
        # We'll estimate them based on typical view ratios.
        # These ratios are assumptions and are key to our estimation.
        like_ratio = 0.04  # Assume 4% of viewers leave a like
        dislike_to_like_ratio = 0.05 # Assume dislikes are 5% of likes
        comment_ratio = 0.005 # Assume 0.5% of viewers leave a comment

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
    
    # Load the trained model and the column list
    try:
        model_data = joblib.load('ad_predictor_data.pkl')
        model = model_data['model']
        model_columns = model_data['columns']
    except FileNotFoundError:
        print("Model file 'ad_predictor_data.pkl' not found! Please run 'train_model.py' first.")
        return

    print("--- YouTube Ad Count Predictor (from URL) ---")
    
    # 1. Get YouTube URL from user
    video_url = input("Enter the YouTube video URL: ")
    
    # Fetch and estimate video data
    data = fetch_and_estimate_data(video_url)
    
    if data is None:
        return # Stop if fetching failed
        
    print("\n--- Fetched Video Data ---")
    print(f"Title: {data['title']}")
    print(f"Channel: {data['author']}")
    print(f"Views: {data['views']:,}")
    print(f"Duration: {data['duration_seconds']/60:.2f} minutes")
    print("----------------------------")
    print(f"Estimated Likes: {data['likes']:,} (based on view count)")
    print(f"Estimated Dislikes: {data['dislikes']:,} (based on estimated likes)")
    print(f"Estimated Comments: {data['comment_count']:,} (based on view count)")
    print("----------------------------")
    
    # 2. Get category confirmation from user (crucial step)
    categories = {
        1: "Film & Animation", 2: "Autos & Vehicles", 10: "Music", 
        15: "Pets & Animals", 17: "Sports", 19: "Travel & Events", 
        20: "Gaming", 22: "People & Blogs", 23: "Comedy", 24: "Entertainment",
        25: "News & Politics", 26: "Howto & Style", 27: "Education",
        28: "Science & Technology", 29: "Nonprofits & Activism"
    }
    
    print("\nPlease select the video category:")
    for cid, name in categories.items():
        print(f"  {cid}: {name}")
    category_id = int(input("Enter the category number: "))

    # 3. Assemble the feature data for prediction
    input_data = {col: 0 for col in model_columns}

    # Update with fetched and calculated values
    input_data['views'] = data['views']
    input_data['likes'] = data['likes']
    input_data['dislikes'] = data['dislikes']
    input_data['comment_count'] = data['comment_count']
    input_data['duration_seconds'] = data['duration_seconds']
    input_data['likes_per_view'] = data['likes'] / data['views'] if data['views'] > 0 else 0
    input_data['comments_per_view'] = data['comment_count'] / data['views'] if data['views'] > 0 else 0
    
    # Extract time-based features from the publish date
    input_data['publish_day_of_week'] = data['publish_date'].weekday() # Monday=0, Sunday=6
    input_data['publish_hour'] = data['publish_date'].hour
    
    # Set the selected category's one-hot encoded column to 1
    category_column_name = f'cat_{category_id}'
    if category_column_name in input_data:
        input_data[category_column_name] = 1
    else:
        print(f"Warning: Category ID {category_id} was not in the original training data. Prediction may be inaccurate.")

    # 4. Create DataFrame and predict
    prediction_df = pd.DataFrame([input_data], columns=model_columns)
    
    predicted_count = model.predict(prediction_df)

    print("\n--- Prediction Result ---")
    print(f"Based on the video's data, the predicted number of ads is: {predicted_count[0]:.0f}")

if __name__ == "__main__":
    main()