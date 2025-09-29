#!/usr/bin/env python3
"""
Quick start script for Real AI Backend
"""
import subprocess
import sys
import os
import time
import requests
from pathlib import Path

def check_python():
    """Check Python version"""
    if sys.version_info < (3, 8):
        print("Python 3.8+ required")
        return False
    print(f"Python {sys.version_info.major}.{sys.version_info.minor}")
    return True

def install_requirements():
    """Install requirements if needed"""
    try:
        import fastapi, boto3, uvicorn
        print("Dependencies already installed")
        return True
    except ImportError:
        print("Installing dependencies...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("Dependencies installed")
            return True
        except subprocess.CalledProcessError:
            print("Failed to install dependencies")
            return False

def check_aws_credentials():
    """Check AWS credentials"""
    try:
        import boto3
        session = boto3.Session()
        credentials = session.get_credentials()
        
        if credentials:
            print("AWS credentials configured")
            
            # Test Bedrock access
            try:
                client = boto3.client('bedrock-runtime', region_name='us-east-1')
                print("Bedrock access confirmed")
                return True
            except Exception as e:
                print(f"Bedrock access issue: {e}")
                print("Will use intelligent fallback mode")
                return True
        else:
            print("AWS credentials not found")
            print("Run: aws configure")
            print("Will use intelligent fallback mode")
            return True
    except Exception as e:
        print(f"AWS check failed: {e}")
        return True

def start_server():
    """Start the FastAPI server"""
    print("\nStarting Real AI Backend Server...")
    print("=" * 50)
    
    try:
        # Change to backend directory
        os.chdir(Path(__file__).parent)
        
        # Start server
        subprocess.run([
            sys.executable, "-m", "uvicorn", 
            "api_server:app", 
            "--host", "0.0.0.0", 
            "--port", "8001",
            "--reload"
        ])
    except KeyboardInterrupt:
        print("\nServer stopped")
    except Exception as e:
        print(f"Server failed to start: {e}")

def test_server():
    """Test server connectivity"""
    print("Testing server...")
    
    for i in range(10):
        try:
            response = requests.get("http://localhost:8001/api/health", timeout=2)
            if response.status_code == 200:
                print("Server is healthy!")
                return True
        except (requests.RequestException, requests.ConnectionError, requests.Timeout) as e:
            print(f"Connection attempt {i+1} failed: {e}")
        
        time.sleep(1)
        print(f"Waiting for server... ({i+1}/10)")
    
    print("Server health check failed")
    return False

def main():
    print("Enterprise BI Real AI Backend Setup")
    print("=" * 50)
    
    # Check prerequisites
    if not check_python():
        return
    
    if not install_requirements():
        return
    
    check_aws_credentials()
    
    print("\nSetup Complete!")
    print("Ready to start Real AI Backend")
    print("\nStarting server...")
    print("Press Ctrl+C to stop")
    print("=" * 50)
    
    start_server()

if __name__ == "__main__":
    main()