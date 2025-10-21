import subprocess
import sys
import os

def install_requirements():
    print("Installing requirements...")
    try:
        # Install using pip
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Requirements installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Error installing requirements: {e}")
        sys.exit(1)

def install_package():
    print("Installing package...")
    try:
        # Install the package in development mode
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-e", "."])
        print("Package installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Error installing package: {e}")
        sys.exit(1)

def create_directories():
    print("Creating necessary directories...")
    directories = [
        "data/raw",
        "data/processed",
        "data/test_images",
        "models"
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("Directories created successfully!")

def main():
    print("Starting installation process...")
    
    # Install requirements
    install_requirements()
    
    # Install package
    install_package()
    
    # Create directories
    create_directories()
    
    print("\nInstallation completed successfully!")
    print("\nTo run the application:")
    print("1. Generate test images: python generate_test_images.py")
    print("2. Run the web app: streamlit run app.py")

if __name__ == "__main__":
    main() 