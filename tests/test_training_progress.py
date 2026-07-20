import io

from mbrl.util.training_progress import TrainingProgress, format_duration


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def test_format_duration_does_not_wrap_after_one_day():
    assert format_duration(0) == "00:00:00"
    assert format_duration(3661) == "01:01:01"
    assert format_duration(25 * 3600 + 2) == "25:00:02"


def test_epoch_model_and_ac_progress_use_wall_clock_time():
    clock = FakeClock()
    output = io.StringIO()
    progress = TrainingProgress(
        "TEST",
        total_steps=4,
        epoch_length=2,
        refresh_interval=0.1,
        clock=clock,
        run_start=0.0,
        output_file=output,
    )
    progress.start_training()

    clock.advance(1.0)
    progress.update_ac(3, 3)
    progress.update_step(1, ac_updates=3, ac_updates_target=3)

    progress.start_model_train(2)
    progress.model_batch_callback(0, None, None, "train")
    progress.model_batch_callback(0, None, None, "eval")
    progress.model_batch_callback(0, None, None, "train")
    progress.model_epoch_callback(None, 0, 0, 0.0, None, None)
    clock.advance(2.0)
    progress.finish_model_train()

    progress.update_step(2, ac_updates=3, ac_updates_target=3)
    progress.start_epoch(2, epoch=1)
    clock.advance(1.0)
    progress.update_step(3, ac_updates=2, ac_updates_target=3)

    progress.close()
    rendered = output.getvalue()
    assert "TEST Overall (epoch 1)" in rendered
    assert "TEST Overall (epoch 2)" in rendered
    assert "2/4" in rendered
    assert "elapsed_total=00:00:04" in rendered
    assert "AC=3/3" in rendered
    assert "Model train @ env step 2" in rendered
    assert "2 batches" in rendered
    assert "epochs=1" in rendered
