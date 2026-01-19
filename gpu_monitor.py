#!/usr/bin/env python3
"""
GPU Monitor - Real-time GPU usage monitoring during training

Run this script in a separate terminal while training to see GPU usage.
"""

import subprocess
import time
import datetime
import threading

class GPUMonitor:
    def __init__(self):
        self.monitoring = False
        self.monitor_thread = None
        
    def start_monitoring(self, interval=2):
        """Start monitoring GPU usage every 'interval' seconds"""
        if self.monitoring:
            print("Already monitoring!")
            return
            
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, args=(interval,))
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        print(f"GPU monitoring started (interval: {interval}s)")
        print("Press Ctrl+C to stop")
        
    def stop_monitoring(self):
        """Stop monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
        print("GPU monitoring stopped")
        
    def _monitor_loop(self, interval):
        """Main monitoring loop"""
        print("\nTimestamp               | GPU% | Memory(MB) | Temp(°C) | Power(W)")
        print("-" * 70)
        
        while self.monitoring:
            try:
                # Query GPU metrics
                result = subprocess.run([
                    'nvidia-smi', 
                    '--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw',
                    '--format=csv,noheader,nounits'
                ], capture_output=True, text=True, timeout=5)
                
                if result.returncode == 0:
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    lines = result.stdout.strip().split('\n')
                    
                    for i, line in enumerate(lines):
                        if line.strip():
                            values = [v.strip() for v in line.split(',')]
                            if len(values) >= 3:
                                gpu_util = values[0]
                                memory_used = values[1]
                                temp = values[2] if len(values) > 2 else "N/A"
                                power = values[3] if len(values) > 3 else "N/A"
                                
                                gpu_id_str = f"GPU{i}" if len(lines) > 1 else ""
                                print(f"{timestamp} {gpu_id_str:4} | {gpu_util:4}%| {memory_used:8} | {temp:6} | {power:7}")
                else:
                    print(f"{datetime.datetime.now().strftime('%H:%M:%S')} | nvidia-smi error")
                    
            except subprocess.TimeoutExpired:
                print(f"{datetime.datetime.now().strftime('%H:%M:%S')} | nvidia-smi timeout")
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"{datetime.datetime.now().strftime('%H:%M:%S')} | Error: {e}")
                
            time.sleep(interval)

def simple_monitor():
    """Simple one-time GPU status check"""
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print("Current GPU status:")
            print("-" * 50)
            print(result.stdout)
        else:
            print("nvidia-smi command failed")
    except subprocess.TimeoutExpired:
        print("nvidia-smi command timed out")
    except FileNotFoundError:
        print("nvidia-smi not found. Is NVIDIA driver installed?")
    except Exception as e:
        print(f"Error running nvidia-smi: {e}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Monitor GPU usage')
    parser.add_argument('--interval', '-i', type=int, default=2, 
                       help='Monitoring interval in seconds (default: 2)')
    parser.add_argument('--simple', '-s', action='store_true',
                       help='Show simple GPU status and exit')
    
    args = parser.parse_args()
    
    if args.simple:
        simple_monitor()
    else:
        monitor = GPUMonitor()
        try:
            monitor.start_monitoring(args.interval)
            # Keep main thread alive
            while monitor.monitoring:
                time.sleep(1)
        except KeyboardInterrupt:
            monitor.stop_monitoring()
            print("\nGoodbye!")