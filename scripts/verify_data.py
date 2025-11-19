"""
Data integrity verification utility for NASA CMAPSS dataset.

This script calculates SHA256 checksums for raw data files to guard
against supply-chain drift and data corruption. Checksums are cached
in a JSON manifest for fast validation on subsequent runs.
"""
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple


class DataVerificationError(Exception):
    """Raised when data verification fails."""
    pass


class DataVerifier:
    """Handles SHA256 checksums verification for NASA CMAPSS data files."""

    # Define expected raw data files that must be verified
    RAW_DATA_FILES = {
        'train_FD001.txt': 'raw training data for FD001 dataset',
        'test_FD001.txt': 'raw test data for FD001 dataset',
        'RUL_FD001.txt': 'ground truth RUL for FD001 dataset',
    }

    def __init__(self, data_dir: Path = Path('data'), manifest_file: Optional[Path] = None):
        """
        Initialize the data verifier.

        Args:
            data_dir: Path to the data directory
            manifest_file: Path to store/load checksums. Defaults to data/.checksums.json
        """
        self.data_dir = Path(data_dir)
        self.manifest_file = manifest_file or self.data_dir / '.checksums.json'

    def _compute_file_hash(self, filepath: Path, chunk_size: int = 65536) -> str:
        """
        Compute SHA256 hash of a file.

        Args:
            filepath: Path to file
            chunk_size: Size of chunks to read (default 64KB)

        Returns:
            Hexadecimal hash string
        """
        hasher = hashlib.sha256()
        with open(filepath, 'rb') as f:
            while chunk := f.read(chunk_size):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _get_file_size(self, filepath: Path) -> int:
        """Get file size in bytes."""
        return filepath.stat().st_size

    def compute_checksums(self) -> Dict[str, Dict[str, any]]:
        """
        Compute checksums for all raw data files.

        Returns:
            Dictionary mapping filename to {'hash': ..., 'size': ...}

        Raises:
            DataVerificationError: If any file is missing
        """
        checksums = {}

        for filename in self.RAW_DATA_FILES:
            filepath = self.data_dir / filename
            if not filepath.exists():
                raise DataVerificationError(
                    f"Raw data file missing: {filepath}. "
                    f"Expected: {self.RAW_DATA_FILES[filename]}"
                )

            try:
                file_hash = self._compute_file_hash(filepath)
                file_size = self._get_file_size(filepath)
                checksums[filename] = {'hash': file_hash, 'size': file_size}
            except IOError as e:
                raise DataVerificationError(
                    f"Failed to read file {filepath}: {e}"
                ) from e

        return checksums

    def save_manifest(self, checksums: Dict[str, Dict[str, any]]) -> None:
        """
        Save checksums to a JSON manifest file.

        Args:
            checksums: Dictionary of checksums to save
        """
        try:
            with open(self.manifest_file, 'w') as f:
                json.dump(checksums, f, indent=2)
        except IOError as e:
            raise DataVerificationError(
                f"Failed to save manifest to {self.manifest_file}: {e}"
            ) from e

    def load_manifest(self) -> Optional[Dict[str, Dict[str, any]]]:
        """
        Load checksums from manifest file.

        Returns:
            Dictionary of checksums or None if manifest doesn't exist
        """
        if not self.manifest_file.exists():
            return None

        try:
            with open(self.manifest_file, 'r') as f:
                return json.load(f)
        except (IOError, json.JSONDecodeError) as e:
            raise DataVerificationError(
                f"Failed to load manifest from {self.manifest_file}: {e}"
            ) from e

    def verify_files(self, verbose: bool = True) -> Tuple[bool, str]:
        """
        Verify data files against cached checksums.

        If no manifest exists, compute and save checksums.
        If manifest exists, verify all files match cached values.

        Args:
            verbose: Print status messages if True

        Returns:
            Tuple of (success: bool, message: str)
        """
        existing_manifest = self.load_manifest()

        # If no manifest exists, compute and save checksums
        if existing_manifest is None:
            if verbose:
                print("📝 Computing checksums for raw data files...")
            try:
                checksums = self.compute_checksums()
                self.save_manifest(checksums)
                if verbose:
                    print(f"✓ Checksums saved to {self.manifest_file}")
                    for filename, info in checksums.items():
                        size_mb = info['size'] / (1024 * 1024)
                        print(f"  - {filename}: {size_mb:.1f} MB, hash={info['hash'][:16]}...")
                return True, "Checksums computed and saved successfully"
            except DataVerificationError as e:
                return False, str(e)

        # Manifest exists: verify files
        if verbose:
            print("🔍 Verifying data files against cached checksums...")

        try:
            current_checksums = self.compute_checksums()
        except DataVerificationError as e:
            return False, str(e)

        # Check if checksums match
        mismatches = []
        for filename in self.RAW_DATA_FILES:
            if filename not in existing_manifest:
                mismatches.append(f"  - {filename}: missing from manifest")
                continue

            if filename not in current_checksums:
                mismatches.append(f"  - {filename}: file no longer exists")
                continue

            cached = existing_manifest[filename]
            current = current_checksums[filename]

            if cached['hash'] != current['hash']:
                mismatches.append(
                    f"  - {filename}: HASH MISMATCH\n"
                    f"      Expected: {cached['hash']}\n"
                    f"      Got:      {current['hash']}"
                )
            elif cached['size'] != current['size']:
                mismatches.append(
                    f"  - {filename}: SIZE MISMATCH\n"
                    f"      Expected: {cached['size']} bytes\n"
                    f"      Got:      {current['size']} bytes"
                )
            else:
                if verbose:
                    print(f"  ✓ {filename}")

        if mismatches:
            message = "Data integrity check FAILED:\n" + "\n".join(mismatches)
            return False, message

        if verbose:
            print("✓ All data files verified successfully")
        return True, "All data files verified successfully"


def verify_and_fail_fast(data_dir: Path = Path('data')) -> None:
    """
    Verify data integrity; exit with error if verification fails.

    This is the main entry point for the preprocessing pipeline.

    Args:
        data_dir: Path to the data directory

    Raises:
        SystemExit: If verification fails
    """
    verifier = DataVerifier(data_dir=data_dir)
    success, message = verifier.verify_files(verbose=True)

    if not success:
        print(f"\n❌ {message}", file=sys.stderr)
        sys.exit(1)

    print()  # blank line for readability


if __name__ == '__main__':
    verify_and_fail_fast()
