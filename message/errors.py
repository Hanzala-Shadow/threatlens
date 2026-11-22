class AnalysisError(Exception):
    def __init__(self, code, message, http_status=200, retryable=False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.retryable = retryable
