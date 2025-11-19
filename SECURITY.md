# Security Policy

This document describes the security practices and dependency management for this project.

## Dependency Management

### Pinned Versions

All runtime dependencies are pinned to specific versions in `src/requirements.txt` to ensure reproducible builds and prevent unexpected behavior from transitive dependency updates.

**Current runtime dependencies:**
- streamlit==1.51.0
- pandas==2.3.3
- numpy==2.3.5
- plotly==6.5.0
- scikit-learn==1.7.2
- xgboost==3.1.1
- joblib==1.5.2
- psutil==6.1.0

### Lock File with Hashes

A cryptographic lock file `src/requirements.lock` is maintained using `pip-tools` and includes SHA256 hashes for all packages and their transitive dependencies. This protects against supply-chain attacks and ensures integrity verification.

**Key features:**
- All packages pinned to exact versions
- SHA256 hashes included for verification
- Covers all transitive dependencies
- Updated regularly and committed to version control

### Development Dependencies

Development and testing dependencies are listed in `src/requirements-dev.txt` and include:
- pytest / pytest-cov (testing)
- ruff / black (code quality)
- pip-audit (security scanning)
- pip-tools (dependency management)

## Updating Dependencies

### Workflow for Minor/Patch Updates

1. **Review available updates:**
   ```bash
   cd src
   pip-compile --upgrade-all requirements.txt
   ```

2. **Run security audit before committing:**
   ```bash
   pip-audit -r requirements.lock
   ```

3. **Test thoroughly:**
   ```bash
   pip install -r requirements.lock
   python -m pytest
   ```

4. **Commit changes:**
   ```bash
   git add src/requirements.txt src/requirements.lock
   git commit -m "chore: update dependencies"
   ```

### Workflow for Major Version Updates

1. Update specific package in `src/requirements.txt`
2. Regenerate lock file with hashes
3. Run integration tests
4. Run pip-audit
5. Document breaking changes (if any)
6. Update README if needed

## Data Integrity

### SHA256 Checksum Verification

Raw data files are verified using SHA256 checksums computed at preprocessing time. This prevents processing of corrupted or tampered data.

**Verification process:**

1. Before running preprocessing, `scripts/verify_data.py` is automatically called
2. On first run: Checksums are computed and cached in `data/.checksums.json`
3. On subsequent runs: Current file hashes are verified against cached values
4. If verification fails: Preprocessing stops immediately with clear error message

**Manual verification:**
```bash
python scripts/verify_data.py
```

## CI/CD Security

### Automated Security Checks

GitHub Actions workflows automatically:

1. **Run `pip-audit`** on locked requirements to detect known vulnerabilities
2. **Validate lock file consistency** to ensure it matches requirements.txt
3. **Run on schedule** (daily at 2 AM UTC) to catch newly discovered vulnerabilities
4. **Fail the build** if vulnerabilities are found

### Workflow Triggers

The `.github/workflows/security-audit.yml` workflow runs:
- On push to main/develop branches
- On pull requests to main/develop
- Daily at 2 AM UTC (scheduled)

## Application Hardening

### Artifact Loading Safety

The dashboard (`src/app.py`) includes multiple security layers for loading model artifacts:

1. **Path traversal prevention**: All file paths are resolved and validated to prevent directory traversal attacks
2. **File existence validation**: Ensures all required artifacts exist before loading
3. **File size validation**: Guards against loading unexpectedly large files that may be corrupted or malicious
4. **JSON/pickle validation**: Files are validated before parsing/unpickling
5. **Error logging**: Security events are logged for monitoring

**Maximum file sizes:**
- XGBoost model: 50 MB
- Scaler (pickle): 10 MB
- JSON config files: 5 MB

## Vulnerability Reporting

If you discover a security vulnerability, please email security@example.com with:
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if available)

**Do not** create a public issue for security vulnerabilities.

## Security Best Practices

### For Development

1. Always use pinned versions from `requirements.txt` or `requirements.lock`
2. Run `pip-audit` before committing dependency changes
3. Keep dependencies updated regularly
4. Run full test suite before merging
5. Review dependency changes in pull requests

### For Deployment

1. Use `requirements.lock` with hashes for production deployments
2. Run data verification before processing new data
3. Monitor application logs for security events
4. Keep the application updated with latest patches
5. Validate all input data (if accepting external data)

### For Data Processing

1. Always run data verification before preprocessing
2. Monitor for unexpected changes to raw data files
3. Keep checksums file (`data/.checksums.json`) under version control
4. Review checksums when expected files change

## Further Reading

- [OWASP: Supply Chain Attacks](https://owasp.org/www-community/attacks/Supply_Chain_Attack)
- [Python: Security Considerations](https://docs.python.org/3/library/security_warnings.html)
- [pip-audit Documentation](https://pypi.org/project/pip-audit/)
- [pip-tools Documentation](https://pypi.org/project/pip-tools/)
