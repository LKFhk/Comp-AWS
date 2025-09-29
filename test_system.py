#!/usr/bin/env python3
"""
Test the full system integration
"""
import requests
import time

def test_system():
    print("Testing Full System Integration...")
    
    services = [
        ("Demo Backend", "http://localhost:5000/api/health"),
        ("ML Service", "http://localhost:5001/status"),
        ("Agent Service", "http://localhost:5002/api/agent/health"),
        ("Frontend", "http://localhost:8000/demos/index.html")
    ]
    
    for service_name, url in services:
        try:
            print(f"Testing {service_name}...")
            if service_name == "Frontend":
                # Just check if we can connect
                response = requests.get(url, timeout=5)
                if response.status_code == 200:
                    print(f"[OK] {service_name} is accessible")
                else:
                    print(f"[WARNING] {service_name} returned {response.status_code}")
            else:
                response = requests.get(url, timeout=5)
                if response.status_code == 200:
                    print(f"[OK] {service_name} is healthy")
                else:
                    print(f"[WARNING] {service_name} returned {response.status_code}")
        except requests.exceptions.ConnectionError:
            print(f"[INFO] {service_name} not running (expected if not started)")
        except Exception as e:
            print(f"[ERROR] {service_name} test failed: {e}")
    
    print("\nSystem test completed!")
    print("To test the full system:")
    print("1. Run start.bat")
    print("2. Choose [1] Demo Mode or [2] Real AI Mode")
    print("3. Open http://localhost:8000/demos/index.html")
    print("4. For Real AI Mode, add ?mode=real to the URL")

if __name__ == "__main__":
    test_system()