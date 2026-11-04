

# Harbor additions; the complete SWE-agent/spreadsheet.Dockerfile is prepended.
COPY wheels/ /tmp/verifier-wheels/
RUN pip install --no-index --find-links=/tmp/verifier-wheels openpyxl==3.1.5 tqdm==4.67.1 \
    && rm -rf /tmp/verifier-wheels
RUN mkdir -p /mnt/spreadsheet_data /mnt/spreadsheet_output /workspace
