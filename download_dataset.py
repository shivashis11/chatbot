"""
download_dataset.py — Download the Twitter Airline Sentiment dataset
"""
import urllib.request
import os

# Kaggle datasets mirror / alternative source
URLS = [
    "https://raw.githubusercontent.com/dsrscientist/dataset1/master/Tweets.csv",
    "https://raw.githubusercontent.com/quankiquanki/airline-sentiment/master/Tweets.csv",
]

def download():
    if os.path.exists("Tweets.csv"):
        print("Dataset already exists!")
        return True
    
    for url in URLS:
        try:
            print(f"Trying: {url[:60]}...")
            urllib.request.urlretrieve(url, "Tweets.csv")
            # Verify file is not empty
            size = os.path.getsize("Tweets.csv")
            if size > 1000:
                print(f"Downloaded! Size: {size / 1024 / 1024:.1f} MB")
                return True
            else:
                os.remove("Tweets.csv")
        except Exception as e:
            print(f"  Failed: {e}")
    
    print("\nCould not auto-download. Please download manually:")
    print("1. Go to: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment")
    print("2. Download Tweets.csv")
    print("3. Place it in this folder")
    return False

if __name__ == "__main__":
    download()
