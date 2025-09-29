#!/usr/bin/env python3
"""
Enterprise BI Platform - Development Server
Runs a local HTTP server for testing the platform
"""

import http.server
import socketserver
import webbrowser
import os
import sys
import subprocess
import argparse
import time
import platform
import socket
from pathlib import Path
from typing import List

class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Custom handler with CORS headers for development"""
    
    def do_GET(self):
        super().do_GET()
    
    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', '*')
        super().end_headers()

    def log_message(self, format, *args):
        """Custom logging with colors"""
        message = format % args
        if "GET" in message:
            print(f"\033[92m[SERVER]\033[0m {message}")
        elif "POST" in message:
            print(f"\033[94m[SERVER]\033[0m {message}")
        else:
            print(f"\033[93m[SERVER]\033[0m {message}")

def check_port_usage(port=8000, auto_kill=False):
    """Check if port is in use using socket binding first"""
    # First try to bind to the port directly
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('localhost', port))
        return True  # Port is free
    except OSError:
        pass  # Port is in use
    
    # If port is in use and we want to auto-kill, try platform-specific approach
    if not auto_kill:
        return False
    
    try:
        # Get platform-specific netstat command
        system = platform.system().lower()
        if system == 'windows':
            cmd = ['netstat', '-ano']
            pid_column = -1
        elif system == 'linux':
            cmd = ['netstat', '-tulpn']
            pid_column = -1
        elif system == 'darwin':  # macOS
            cmd = ['netstat', '-an']
            pid_column = None  # macOS netstat doesn't show PIDs easily
        else:
            print(f"Unsupported platform: {system}")
            return False
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        lines = result.stdout.split('\n')
        pids = []
        
        for line in lines:
            if f':{port}' in line and ('LISTENING' in line or 'LISTEN' in line):
                parts = line.split()
                if len(parts) >= 5 and pid_column is not None:
                    pid_info = parts[pid_column]
                    # Extract PID from formats like "1234/python" or just "1234"
                    pid = pid_info.split('/')[0] if '/' in pid_info else pid_info
                    if pid.isdigit():
                        pids.append(pid)
        
        if pids:
            print(f"Port {port} is in use by process(es): {', '.join(set(pids))}")
            
            if auto_kill:
                response = 'y'
                print("Auto-killing processes...")
            else:
                response = input(f"Kill these processes to free port {port}? (y/N): ").strip().lower()
            
            if response in ['y', 'yes']:
                system = platform.system().lower()
                for pid in set(pids):
                    try:
                        if system == 'windows':
                            subprocess.run(['taskkill', '/F', '/PID', pid], check=True, capture_output=True, timeout=10)
                        else:
                            subprocess.run(['kill', '-9', pid], check=True, capture_output=True, timeout=10)
                        print(f"Killed process {pid}")
                    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
                        print(f"Failed to kill process {pid}: {e}")
                
                # Wait for processes to fully terminate
                print("Waiting for processes to terminate...")
                time.sleep(2)
                
                # Check if port is now free
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                        s.bind(('localhost', port))
                    print(f"Port {port} is now free")
                    return True
                except OSError:
                    print(f"Port {port} is still in use, will find alternative")
                    return True  # Continue anyway, find_free_port will handle it
            else:
                return False
        return True
    except (subprocess.TimeoutExpired, FileNotFoundError, Exception) as e:
        print(f"Error checking port usage: {e}")
        return False

def find_free_port(start_port=8000):
    """Find a free port starting from start_port"""
    for port in range(start_port, start_port + 100):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(('localhost', port))
            print(f"Found available port: {port}")
            return port
        except OSError:
            continue
    return None

def main():
    """Main server function"""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Enterprise BI Platform Development Server')
    parser.add_argument('--kill', '-k', action='store_true', 
                       help='Automatically kill processes using port 8000')
    parser.add_argument('--port', '-p', type=int, default=8000,
                       help='Port to use (default: 8000)')
    parser.add_argument('--no-browser', action='store_true',
                       help='Do not automatically open browser')
    args = parser.parse_args()
    
    # Change to project root directory (parent of scripts)
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    os.chdir(project_dir)
    
    # Check if demos directory exists
    demos_dir = project_dir / 'demos'
    if not demos_dir.exists():
        print(f"Demos directory not found at {demos_dir}")
        print("Available directories:")
        for item in project_dir.iterdir():
            if item.is_dir():
                print(f"  {item.name}")
        sys.exit(1)
    
    # Check if port is available
    if not check_port_usage(args.port, auto_kill=args.kill):
        print(f"Port {args.port} is still in use. Finding alternative port...")
    
    # Find free port
    port = find_free_port(args.port)
    if not port:
        print("Could not find a free port!")
        sys.exit(1)
    
    if port != args.port:
        print(f"Using alternative port {port} instead of {args.port}")
    
    # Server configuration
    handler = CustomHTTPRequestHandler
    
    print("MarketIQ AI Platform - Development Server")
    print("=" * 50)
    print(f"Serving directory: {project_dir}")
    print(f"Server URL: http://localhost:{port}")
    print(f"MarketIQ Platform: http://localhost:{port}/demos/index.html")
    print("=" * 50)
    
    try:
        # Create server with SO_REUSEADDR
        class ReusableTCPServer(socketserver.TCPServer):
            allow_reuse_address = True
        
        with ReusableTCPServer(("", port), handler) as httpd:
            print(f"Server started on port {port}")
            print("Server logs:")
            print("-" * 30)
            
            # Open browser automatically (unless disabled)
            if not args.no_browser:
                try:
                    webbrowser.open(f'http://localhost:{port}/demos/index.html')
                    print(f"Opened MarketIQ platform in browser")
                except Exception as e:
                    print(f"Could not open browser automatically: {e}")
                    print(f"   Please open http://localhost:{port}/demos/index.html manually")
            
            print("\nPress Ctrl+C to stop the server")
            print("-" * 30)
            
            # Start serving
            httpd.serve_forever()
            
    except KeyboardInterrupt:
        print("\n\nServer stopped by user")
        print("Thanks for testing MarketIQ AI Platform!")
    except Exception as e:
        print(f"\nServer error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()