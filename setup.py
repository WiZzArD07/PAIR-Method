import subprocess
import sys
import os
import time
import shutil
from pathlib import Path
import tempfile
import platform

def get_pytorch_command():
    """Get the appropriate PyTorch installation command based on system"""
    system = platform.system()
    if system == "Windows":
        return ["torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu118"]
    else:
        return ["torch", "torchvision"]

def clean_temp_files():
    """Clean temporary files that might be locked"""
    temp_dir = tempfile.gettempdir()
    for item in os.listdir(temp_dir):
        if item.startswith('pip-') or item.endswith('.whl'):
            try:
                item_path = os.path.join(temp_dir, item)
                if os.path.isfile(item_path):
                    os.remove(item_path)
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
            except Exception as e:
                print(f"Warning: Could not remove {item}: {e}")

def install_package(python_path, package_args, max_retries=3):
    """Install a single package with retries"""
    for attempt in range(max_retries):
        try:
            print(f"Installing {' '.join(package_args)} (Attempt {attempt + 1}/{max_retries})...")
            cmd = [
                str(python_path),
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "--timeout", "100",  # Increase timeout
            ] + package_args
            
            subprocess.run(cmd, check=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"Error installing {' '.join(package_args)}: {e}")
            if attempt < max_retries - 1:
                print("Waiting before retry...")
                time.sleep(10)  # Increased wait time
                clean_temp_files()  # Clean temp files between attempts
            else:
                print(f"Failed to install {' '.join(package_args)} after {max_retries} attempts")
                return False

def install_requirements():
    """Install required packages with error handling and retries"""
    print("Installing required packages...")
    
    # Clean any existing temp files
    clean_temp_files()
    
    # Create a virtual environment if it doesn't exist
    venv_path = Path("venv")
    if venv_path.exists():
        print("Removing existing virtual environment...")
        shutil.rmtree(venv_path)
    
    print("Creating virtual environment...")
    subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
    
    # Determine the python path
    if os.name == 'nt':  # Windows
        python_path = venv_path / "Scripts" / "python"
    else:  # Unix/Linux
        python_path = venv_path / "bin" / "python"
    
    # Upgrade pip first using python -m pip
    print("Upgrading pip...")
    try:
        subprocess.run([
            str(python_path),
            "-m",
            "pip",
            "install",
            "--upgrade",
            "pip",
            "--timeout", "100"
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Warning: Could not upgrade pip: {e}")
        print("Continuing with installation...")
    
    # Install PyTorch first
    print("Installing PyTorch...")
    pytorch_args = get_pytorch_command()
    if not install_package(python_path, pytorch_args):
        print("Failed to install PyTorch. Please check your system requirements.")
        return False
    
    # Read requirements
    with open("requirements.txt", "r") as f:
        requirements = [line.strip() for line in f if line.strip() and not line.startswith("#") and not line.startswith("--find-links")]
    
    # Remove torch and torchvision from requirements as they're already installed
    requirements = [req for req in requirements if not req.startswith("torch")]
    
    # Install remaining packages one by one
    failed_packages = []
    for package in requirements:
        if not install_package(python_path, [package]):
            failed_packages.append(package)
    
    if failed_packages:
        print("\nThe following packages failed to install:")
        for package in failed_packages:
            print(f"- {package}")
        return False
    
    print("\nSuccessfully installed all packages!")
    return True

def create_directories():
    """Create necessary directories for the project"""
    print("Creating necessary directories...")
    directories = [
        "src",
        "src/models",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)

def main():
    """Main setup function"""
    try:
        # Create directories
        create_directories()
        
        # Install requirements
        if install_requirements():
            print("\nSetup completed successfully!")
            print("\nTo run the application:")
            if os.name == 'nt':  # Windows
                print("1. Activate the virtual environment:")
                print("   .\\venv\\Scripts\\activate")
                print("2. Run the application:")
                print("   streamlit run run.py")
            else:  # Unix/Linux
                print("1. Activate the virtual environment:")
                print("   source venv/bin/activate")
                print("2. Run the application:")
                print("   streamlit run run.py")
        else:
            print("\nSetup failed. Please check the error messages above.")
            print("Try running the cleanup script and then setup again.")
            sys.exit(1)
            
    except Exception as e:
        print(f"An error occurred during setup: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 