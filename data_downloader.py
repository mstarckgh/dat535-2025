# =============================================================================
# Data Intensive Systems - Predictive Maintenance Project
# Part 1: Data Ingestion - Bronze Layer
# 
# Dataset: MIMII Dataset (Malfunctioning Industrial Machine Investigation and Inspection)
# Source: https://zenodo.org/records/3384388
# =============================================================================

import os
import zipfile
import urllib.request
from datetime import datetime

# =============================================================================
# Configuration
# =============================================================================

# Lakehouse base directory
LAKEHOUSE_BASE = "/home/ubuntu/spark-data"

# Available machines in MIMII dataset
MACHINES = {
    "valve": "Valve recordings",
    "fan": "Fan recordings", 
    "pump": "Pump recordings",
    "slider": "Slider recordings"
}

# Available energy levels (SNR variations)
ENERGY_LEVELS = ["-6", "0", "6"]  # dB levels

# =============================================================================
# Helper Functions
# =============================================================================

def create_lakehouse_structure(base_path):
    """
    Creates the medallion architecture directory structure
    
    Structure:
        spark-data/
        ├── raw/                    # Original ZIP files
        ├── bronze/                 # Raw unstructured data
        │   ├── audio/             # Raw audio files
        │   └── metadata/          # Metadata tables
        ├── silver/                # Cleaned & enriched data
        │   └── features/          # Extracted features
        └── gold/                  # Business-ready analytics
            ├── predictions/       # ML predictions
            ├── metrics/           # Model performance
            └── aggregations/      # Business insights
    """
    directories = [
        f"{base_path}/raw",
        f"{base_path}/bronze/audio",
        f"{base_path}/bronze/metadata",
        f"{base_path}/silver/features",
        f"{base_path}/gold/predictions",
        f"{base_path}/gold/metrics",
        f"{base_path}/gold/aggregations"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created: {directory}")
    
    return True


def download_mimii_data(machine_type, energy_level, base_path):
    """
    Downloads MIMII dataset for specified machine and energy level
    
    Args:
        machine_type: One of ['valve', 'fan', 'pump', 'slider']
        energy_level: One of ['-6', '0', '6'] (dB SNR)
        base_path: Base directory for lakehouse
    
    Returns:
        Path to downloaded ZIP file
    """
    # Construct filename and URL
    file_name = f"{energy_level}_dB_{machine_type}.zip"
    zenodo_url = f"https://zenodo.org/records/3384388/files/{file_name}?download=1"
    
    # Download path
    raw_dir = f"{base_path}/raw"
    zip_path = os.path.join(raw_dir, file_name)
    
    # Check if already downloaded
    if os.path.isfile(zip_path):
        file_size_mb = os.path.getsize(zip_path) / (1024 * 1024)
        print(f"✓ File already exists: {file_name} ({file_size_mb:.1f} MB)")
        return zip_path
    
    # Download with progress
    print(f"⬇ Downloading: {file_name}")
    print(f"  URL: {zenodo_url}")
    
    try:
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(downloaded / total_size * 100, 100)
            mb_downloaded = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"\r  Progress: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end='')
        
        urllib.request.urlretrieve(zenodo_url, zip_path, show_progress)
        print()  # New line after progress
        print(f"✓ Download completed: {zip_path}")
        return zip_path
        
    except Exception as e:
        print(f"✗ Download failed: {e}")
        return None


def extract_to_bronze(zip_path, machine_type, energy_level, base_path):
    """
    Extracts audio files to bronze layer with proper structure
    
    Bronze structure:
        bronze/audio/
        └── {energy_level}_dB_{machine_type}/
            ├── id_00/
            │   ├── normal/
            │   │   └── *.wav
            │   └── abnormal/
            │       └── *.wav
            ├── id_02/
            └── ...
    
    Args:
        zip_path: Path to downloaded ZIP file
        machine_type: Machine type
        energy_level: Energy level
        base_path: Base lakehouse directory
    
    Returns:
        Path to extracted directory
    """
    # Target directory in bronze layer
    bronze_audio_dir = f"{base_path}/bronze/audio"
    extract_dir = os.path.join(bronze_audio_dir, f"{energy_level}_dB_{machine_type}")
    
    # Check if already extracted
    if os.path.exists(extract_dir) and os.listdir(extract_dir):
        print(f"✓ Already extracted: {extract_dir}")
        return extract_dir
    
    print(f"📦 Extracting: {os.path.basename(zip_path)}")
    print(f"  Target: {extract_dir}")
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Get all members
            members = zip_ref.namelist()
            total_files = len([m for m in members if not m.endswith('/')])
            extracted_count = 0
            
            for member in members:
                # Remove the top-level machine directory from path
                # e.g., "pump/id_00/normal/file.wav" -> "id_00/normal/file.wav"
                if member.startswith(f"{machine_type}/"):
                    relative_path = member[len(f"{machine_type}/"):]
                    
                    if not relative_path:  # Skip empty paths
                        continue
                    
                    target_path = os.path.join(extract_dir, relative_path)
                    
                    # Create directory structure
                    if member.endswith('/'):
                        os.makedirs(target_path, exist_ok=True)
                    else:
                        # Extract file
                        target_dir = os.path.dirname(target_path)
                        os.makedirs(target_dir, exist_ok=True)
                        
                        with open(target_path, 'wb') as f:
                            f.write(zip_ref.read(member))
                        
                        extracted_count += 1
                        if extracted_count % 100 == 0:
                            print(f"\r  Extracted: {extracted_count}/{total_files} files", end='')
            
            print(f"\r  Extracted: {extracted_count}/{total_files} files")
            print(f"✓ Extraction completed")
            return extract_dir
            
    except Exception as e:
        print(f"✗ Extraction failed: {e}")
        return None


def analyze_bronze_structure(bronze_path):
    """
    Analyzes the bronze layer structure and prints statistics
    
    Args:
        bronze_path: Path to bronze audio directory
    
    Returns:
        Dictionary with statistics
    """
    print(f"\n{'='*60}")
    print(f"Bronze Layer Analysis")
    print(f"{'='*60}")
    
    stats = {
        'total_files': 0,
        'machines': {},
        'total_size_mb': 0
    }
    
    for root, dirs, files in os.walk(bronze_path):
        wav_files = [f for f in files if f.endswith('.wav')]
        
        if wav_files:
            # Extract machine ID and label from path
            path_parts = root.split(os.sep)
            
            if len(path_parts) >= 2:
                machine_id = path_parts[-2]  # e.g., 'id_00'
                label = path_parts[-1]        # e.g., 'normal' or 'abnormal'
                
                if machine_id not in stats['machines']:
                    stats['machines'][machine_id] = {'normal': 0, 'abnormal': 0}
                
                stats['machines'][machine_id][label] = len(wav_files)
                stats['total_files'] += len(wav_files)
                
                # Calculate size
                for f in wav_files:
                    file_path = os.path.join(root, f)
                    stats['total_size_mb'] += os.path.getsize(file_path) / (1024 * 1024)
    
    # Print summary
    print(f"\nDirectory: {bronze_path}")
    print(f"Total files: {stats['total_files']}")
    print(f"Total size: {stats['total_size_mb']:.2f} MB")
    
    print(f"\nBreakdown by machine:")
    print(f"{'Machine ID':<12} {'Normal':<10} {'Abnormal':<10} {'Total':<10}")
    print("-" * 45)
    
    total_normal = 0
    total_abnormal = 0
    
    for machine_id in sorted(stats['machines'].keys()):
        normal = stats['machines'][machine_id].get('normal', 0)
        abnormal = stats['machines'][machine_id].get('abnormal', 0)
        total = normal + abnormal
        
        total_normal += normal
        total_abnormal += abnormal
        
        print(f"{machine_id:<12} {normal:<10} {abnormal:<10} {total:<10}")
    
    print("-" * 45)
    print(f"{'TOTAL':<12} {total_normal:<10} {total_abnormal:<10} {stats['total_files']:<10}")
    
    # Class balance
    if total_normal + total_abnormal > 0:
        normal_pct = (total_normal / (total_normal + total_abnormal)) * 100
        abnormal_pct = (total_abnormal / (total_normal + total_abnormal)) * 100
        print(f"\nClass distribution:")
        print(f"  Normal: {normal_pct:.1f}%")
        print(f"  Abnormal: {abnormal_pct:.1f}%")
    
    return stats


# =============================================================================
# Main Execution Function
# =============================================================================

def setup_mimii_lakehouse(machine_type="pump", energy_level="6", base_path=LAKEHOUSE_BASE, keep_zip=False):
    """
    Complete setup: download, extract, and organize MIMII data
    
    Args:
        machine_type: Type of machine to download
        energy_level: Energy level (SNR) to download
        base_path: Base directory for lakehouse
        keep_zip: If False, removes ZIP after extraction (saves ~10GB)
    
    Returns:
        Path to bronze data directory
    """
    print(f"\n{'='*60}")
    print(f"MIMII Dataset Setup - Medallion Architecture")
    print(f"{'='*60}")
    print(f"Machine: {machine_type}")
    print(f"Energy Level: {energy_level} dB")
    print(f"Lakehouse Base: {base_path}")
    print(f"Cluster: 8 vCPU, 16GB RAM, 80GB Disk")
    print(f"{'='*60}\n")
    
    # Validate inputs
    if machine_type not in MACHINES:
        print(f"✗ Invalid machine type: {machine_type}")
        print(f"  Available: {list(MACHINES.keys())}")
        return None
    
    if energy_level not in ENERGY_LEVELS:
        print(f"✗ Invalid energy level: {energy_level}")
        print(f"  Available: {ENERGY_LEVELS}")
        return None
    
    # Check if data already exists in Bronze layer
    bronze_audio_dir = f"{base_path}/bronze/audio"
    bronze_dir = os.path.join(bronze_audio_dir, f"{energy_level}_dB_{machine_type}")
    
    if os.path.exists(bronze_dir) and os.listdir(bronze_dir):
        print("✓ Data already exists in Bronze layer!")
        print(f"  Location: {bronze_dir}")
        
        # Quick validation check
        file_count = sum(len([f for f in files if f.endswith('.wav')]) 
                        for _, _, files in os.walk(bronze_dir))
        
        if file_count > 0:
            print(f"  Found {file_count} WAV files")
            print("\nSkipping download and extraction.")
            print("If you want to re-download, delete the Bronze directory first:")
            print(f"  rm -rf {bronze_dir}")
            
            # Analyze and return
            print("\nAnalyzing existing Bronze layer...")
            stats = analyze_bronze_structure(bronze_dir)
            return bronze_dir
        else:
            print("  ⚠ Directory exists but no WAV files found - re-downloading...")
    
    # Step 1: Create lakehouse structure
    print("Step 1: Creating lakehouse structure...")
    create_lakehouse_structure(base_path)
    print()
    
    # Step 2: Download data
    print("Step 2: Downloading MIMII dataset...")
    zip_path = download_mimii_data(machine_type, energy_level, base_path)
    if not zip_path:
        return None
    print()
    
    # Step 3: Extract to bronze layer
    print("Step 3: Extracting to Bronze layer...")
    bronze_dir = extract_to_bronze(zip_path, machine_type, energy_level, base_path)
    if not bronze_dir:
        return None
    print()
    
    # Step 4: Analyze bronze layer
    print("Step 4: Analyzing Bronze layer...")
    stats = analyze_bronze_structure(bronze_dir)
    print()
    
    # Step 5: Cleanup ZIP file if requested
    if not keep_zip:
        print("Step 5: Cleaning up raw files...")
        try:
            if os.path.exists(zip_path):
                size_mb = os.path.getsize(zip_path) / (1024 * 1024)
                os.remove(zip_path)
                print(f"✓ Removed ZIP file (freed {size_mb:.2f} MB)")
            else:
                print(f"✓ ZIP file already removed")
        except Exception as e:
            print(f"⚠ Could not remove ZIP: {e}")
        print()
    
    # Summary
    print(f"{'='*60}")
    print(f"✓ Setup Complete!")
    print(f"{'='*60}")
    print(f"Bronze data location: {bronze_dir}")
    print(f"Total files ingested: {stats['total_files']}")
    print(f"Total size: {stats['total_size_mb']:.2f} MB")
    print(f"\nNext steps:")
    print(f"  1. Run metadata extraction (Bronze → Metadata)")
    print(f"  2. Extract MFCC features (Bronze → Silver)")
    print(f"  3. Train ML models (Silver → Gold)")
    print(f"{'='*60}\n")
    
    return bronze_dir


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == "__main__":
    # Setup for pump machine at 6dB energy level
    bronze_path = setup_mimii_lakehouse(
        machine_type="pump",
        energy_level="6",
        base_path="/home/ubuntu/spark-data"
    )
    
    # Optional: Download additional machines
    # Uncomment to download more data
    
    setup_mimii_lakehouse(machine_type="valve", energy_level="6")
    setup_mimii_lakehouse(machine_type="fan", energy_level="6")
    setup_mimii_lakehouse(machine_type="slider", energy_level="6")
