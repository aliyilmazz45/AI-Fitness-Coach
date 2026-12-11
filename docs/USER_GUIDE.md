# Prototype user guide

Development stopped on 11 December 2026. The interface is Turkish. This is an experimental prototype with known form/counting errors; see [final status](PUBLIC_STATUS.md).

## Start

Follow [README](../README.md), then run `Baslat.cmd` or `scripts/run_app.py`. Open a camera or an existing video, and stop the session with the stop button. Camera frames are processed locally and are not recorded for training.

MediaPipe Full must be downloaded separately. Exported live JSON models are included. Local source-derived Ghost references are optional artifacts; without them the app uses text guidance. Historical full-source Torch analysis requires additional local checkpoints and registered source manifests.

## Manual exercise mode

Select one of the 13 exercises. Frame the required joints, wait for stable preparation and the countdown, then perform full cycles. The Ghost appears during preparation when available, then hides while the live skeleton remains.

The adaptive counter follows the person's movement range while still applying minimum amplitude, cycle-duration and hysteresis settings. Completed cycles receive correct, incorrect or uncertain form decisions. Total equals correct + incorrect + uncertain.

For E02-E07, form comes from a set/video-trained model applied to the set so far. Assigning that decision to a counted event is not independent per-repetition form validation. A highlighted feature indicates a model deviation; it is not a validated anatomical diagnosis.

E12 Arm V-W form requires a roughly diagonal/side view (30-90 degrees). Counting can continue outside that view, while form becomes uncertain. Occluded or poorly measured joints should not be interpreted as proof of bad technique.

## Automatic mode

The recognizer uses a 3-second sliding window with smoothing and a stability rule. Initial or transitional repetitions can be missed while recognition settles. Low motion can produce rest; low confidence can produce unknown. Unknown/rest behavior has not received complete independent physical validation.

## Sitting posture

The separate posture mode tracks appropriate, inappropriate and unmeasurable duration. It does not count repetitions. Its geometry/classification is experimental and not a medical assessment; independent physical posture accuracy was not established in the final audit.

## Stop and troubleshoot

Stopping ends the session and clears stale results. Changing mode/exercise begins a new analysis context. Historical full-source results require natural video completion rather than early stopping.

If a camera cannot open, check Windows camera privacy permissions, competing applications and the selected device number. Camera access succeeded in a prior local test, but the final independent audit used existing videos and did not establish full physical-camera acceptance.

No packaged executable, final course PDF or PPTX is supplied.
