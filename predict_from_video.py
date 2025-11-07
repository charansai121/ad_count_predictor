# predict_from_video.py

import joblib
import pandas as pd
from moviepy import VideoFileClip
import os

def get_video_duration(filepath):
    """Extracts the duration of a video file in seconds."""
    try:
        clip = VideoFileClip(filepath)
        duration = clip.duration
        clip.close()
        return duration
    except Exception as e:
        print(f"Error reading video file: {e}")
        return None

def main():
    """Main function to run the interactive prediction."""
    
    # Load the trained model and the column list
    try:
        model_data = joblib.load('ad_predictor_data.pkl')
        model = model_data['model']
        model_columns = model_data['columns']
    except FileNotFoundError:
        print("Model file not found! Please run 'train_model.py' first.")
        return

    print("--- YouTube Ad Count Predictor ---")
    
    # 1. Get video file and extract duration
    video_path = input("Enter the path to your video file: ")
    if not os.path.exists(video_path):
        print("File not found. Please check the path.")
        return
        
    duration = get_video_duration(video_path)
    if duration is None:
        return
        
    print(f"\nVideo duration detected: {duration:.2f} seconds ({duration/60:.2f} minutes)")

    # 2. Get interactive inputs from the user
    print("\nPlease provide the expected stats for this video:")
    views = int(input("Expected views (e.g., 500000): "))
    likes = int(input("Expected likes (e.g., 25000): "))
    dislikes = int(input("Expected dislikes (e.g., 1000): "))
    comment_count = int(input("Expected comment count (e.g., 2000): "))
    
    # List of categories based on the Kaggle dataset's `US_category_id.json`
    categories = {
        1: "Film & Animation", 2: "Autos & Vehicles", 10: "Music", 
        15: "Pets & Animals", 17: "Sports", 19: "Travel & Events", 
        20: "Gaming", 22: "People & Blogs", 23: "Comedy", 24: "Entertainment",
        25: "News & Politics", 26: "Howto & Style", 27: "Education",
        28: "Science & Technology", 29: "Nonprofits & Activism"
    }
    
    print("\nSelect a video category:")
    for cid, name in categories.items():
        print(f"  {cid}: {name}")
    category_id = int(input("Enter the category number: "))

    # 3. Assemble the feature data for prediction
    # Start with a dictionary of all zeros
    input_data = {col: 0 for col in model_columns}

    # Update with user inputs and calculated values
    input_data['views'] = views
    input_data['likes'] = likes
    input_data['dislikes'] = dislikes
    input_data['comment_count'] = comment_count
    input_data['duration_seconds'] = duration
    input_data['likes_per_view'] = likes / views if views > 0 else 0
    input_data['comments_per_view'] = comment_count / views if views > 0 else 0
    
    # These features are not directly input, so we use a common default (e.g., midweek, afternoon)
    input_data['publish_day_of_week'] = 3 # Wednesday
    input_data['publish_hour'] = 15 # 3 PM
    
    # Set the selected category's one-hot encoded column to 1
    category_column_name = f'cat_{category_id}'
    if category_column_name in input_data:
        input_data[category_column_name] = 1
    else:
        print(f"Warning: Category ID {category_id} was not in the original training data. Prediction may be inaccurate.")

    # 4. Create DataFrame and predict
    # Convert the dictionary to a DataFrame, ensuring the column order is correct
    prediction_df = pd.DataFrame([input_data], columns=model_columns)
    
    predicted_count = model.predict(prediction_df)

    print("\n--- Prediction Result ---")
    print(f"Based on your inputs, the predicted number of ads is: {predicted_count[0]:.0f}")

if __name__ == "__main__":
    main()