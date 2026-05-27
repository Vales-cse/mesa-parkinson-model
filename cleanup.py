#!/usr/bin/env python3
"""
Cleanup script to remove all generated files (graphs, logs, processed data).
"""
# I GENERATED THIS FILE, SO USE IT WITH CAUTION :D
import shutil
from pathlib import Path


def cleanup():
    """Remove all generated data directories."""
    
    print("="*50)
    print("CLEANUP SCRIPT")
    print("="*50)
    
    directories_to_clean = [
        "data/graphs",
        "data/logs",
        "data/processed",
        "data/raw"
    ]
    
    files_to_keep = [
        "data/.gitkeep"  # Optional: to keep empty directory in git
    ]
    
    for dir_path in directories_to_clean:
        path = Path(dir_path)
        if path.exists():
            shutil.rmtree(path)
            print(f":( Removed: {dir_path}")
            
            # Recreate empty directory
            path.mkdir(parents=True)
            print(f":D Recreated: {dir_path}")
        else:
            print(f":D Directory not found: {dir_path}")
    
    # Also clean any .graphml, .json, .csv files in root data directory
    data_dir = Path("data")
    for pattern in ["*.graphml", "*.json", "*.csv", "*.log"]:
        for file in data_dir.glob(pattern):
            file.unlink()
            print(f":( Removed: {file}")
    
    print("\n:P Cleanup completed!")
    print("   Run 'python compare_scenarios.py' to generate new data.")


def show_disk_usage():
    """Show disk usage of data directories."""
    print("\n Current disk usage:")
    print("-" * 30)
    
    data_dir = Path("data")
    if data_dir.exists():
        total_size = 0
        for item in data_dir.rglob("*"):
            if item.is_file():
                size = item.stat().st_size
                total_size += size
                if size > 1024:
                    print(f"  {item}: {size/1024:.1f} KB")
                else:
                    print(f"  {item}: {size} B")
        
        print("-" * 30)
        if total_size > 1024 * 1024:
            print(f"  Total: {total_size/(1024*1024):.2f} MB")
        elif total_size > 1024:
            print(f"  Total: {total_size/1024:.2f} KB")
        else:
            print(f"  Total: {total_size} B")
    else:
        print("  No data directory found")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Cleanup generated data')
    parser.add_argument('--dry-run', action='store_true', 
                       help='Show what would be deleted without actually deleting')
    parser.add_argument('--disk-usage', action='store_true',
                       help='Show disk usage without cleaning')
    
    args = parser.parse_args()
    
    if args.disk_usage:
        show_disk_usage()
    elif args.dry_run:
        print("DRY RUN - No files will be deleted")
        print("Would remove:")
        for dir_path in ["data/graphs", "data/logs", "data/processed", "data/raw"]:
            path = Path(dir_path)
            if path.exists():
                print(f"  - {dir_path}")
    else:
        cleanup()