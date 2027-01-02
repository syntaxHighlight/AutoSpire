namespace Sts2Bridge.LiveMod;

/// <summary>
/// Tracks consecutive execution failures of the exact same (run, frame, action) tuple
/// to bound retry loops and decide when to stop refunding single-step tokens.
/// </summary>
internal sealed class ActionFailureTracker
{
    private readonly object _gate = new();
    private readonly int _maxConsecutiveFailures;

    private string? _failedRunIdentity;
    private string? _failedFrameFingerprint;
    private int _failedActionIndex = -1;
    private int _consecutiveFailures;

    public ActionFailureTracker(int maxConsecutiveFailures)
    {
        _maxConsecutiveFailures = Math.Max(1, maxConsecutiveFailures);
    }

    public int ConsecutiveFailures
    {
        get { lock (_gate) return _consecutiveFailures; }
    }

    public void Reset()
    {
        lock (_gate)
        {
            ResetLocked();
        }
    }

    public void ResetIfFrameChanged(string runIdentity, string frameFingerprint)
    {
        lock (_gate)
        {
            if (!string.Equals(_failedRunIdentity, runIdentity, StringComparison.Ordinal) ||
                !string.Equals(_failedFrameFingerprint, frameFingerprint, StringComparison.Ordinal))
            {
                ResetLocked();
            }
        }
    }

    public bool IsRetryBudgetExhausted(string runIdentity, string frameFingerprint, int actionIndex)
    {
        lock (_gate)
        {
            return string.Equals(_failedRunIdentity, runIdentity, StringComparison.Ordinal)
                && string.Equals(_failedFrameFingerprint, frameFingerprint, StringComparison.Ordinal)
                && _failedActionIndex == actionIndex
                && _consecutiveFailures >= _maxConsecutiveFailures;
        }
    }

    /// <summary>
    /// Records an execution failure and returns whether a granted step token should still be refunded.
    /// Stops refunding once the retry budget is exhausted so a persistently broken action cannot loop forever.
    /// </summary>
    public bool RecordFailureAndShouldRefund(string runIdentity, string frameFingerprint, int actionIndex)
    {
        lock (_gate)
        {
            if (string.Equals(_failedRunIdentity, runIdentity, StringComparison.Ordinal)
                && string.Equals(_failedFrameFingerprint, frameFingerprint, StringComparison.Ordinal)
                && _failedActionIndex == actionIndex)
            {
                _consecutiveFailures++;
            }
            else
            {
                _failedRunIdentity = runIdentity;
                _failedFrameFingerprint = frameFingerprint;
                _failedActionIndex = actionIndex;
                _consecutiveFailures = 1;
            }
            return _consecutiveFailures < _maxConsecutiveFailures;
        }
    }

    private void ResetLocked()
    {
        _failedRunIdentity = null;
        _failedFrameFingerprint = null;
        _failedActionIndex = -1;
        _consecutiveFailures = 0;
    }
}
