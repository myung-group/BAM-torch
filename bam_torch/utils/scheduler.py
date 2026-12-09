import inspect
import torch.optim.lr_scheduler as lr_scheduler
import pytorch_warmup as warmup


class SignAwareReduceLROnPlateau(lr_scheduler.ReduceLROnPlateau):
    """ReduceLROnPlateau whose relative threshold works for a metric that
    goes negative (e.g. this project's NLL loss, once its log-det term
    turns negative). Torch's own 'rel' mode computes `best * (1 -
    threshold)` unconditionally, which only tightens the bar for best >= 0
    -- for a negative best it LOOSENS the bar as threshold grows, so no
    threshold value can ever make it fire reliably. Mirrors the formula by
    sign instead, keeping genuine percentage semantics (unlike 'abs' mode,
    which would need a magnitude picked in raw loss units).

    A real subclass method (not an instance-attribute monkeypatch) so it
    stays picklable -- state_dict() serializes everything in self.__dict__,
    and an instance-attribute closure isn't picklable there.
    """
    def _is_better(self, a, best):
        if self.mode == "min":
            bar = best * (1 - self.threshold) if best >= 0 else best * (1 + self.threshold)
            return a < bar
        else:  # mode == "max"
            bar = best * (1 + self.threshold) if best >= 0 else best * (1 - self.threshold)
            return a > bar


class LRScheduler:
    """
    Learning rate scheduler class for torch.optim learning rate schedulers

    Notes:
        If no learning rate scheduler is specified in the config the default
        scheduler is warmup_lr_lambda (ocpmodels.common.utils) not no scheduler,
        this is for backward-compatibility reasons. To run without a lr scheduler
        specify scheduler: "Null" in the optim section of the config.

    Args:
        config (dict): Optim dict from the input config
        optimizer (obj): torch optim object
    """

    def __init__(self, optimizer, optim_config, silent=False):
        self.optimizer = optimizer
        self.optim_config = optim_config.copy()
        self.warmup_scheduler = None
        self.silent = silent
        if self.optim_config.get("scheduler"):
            self.scheduler_type = self.optim_config["scheduler"]
        else:
            self.scheduler_type = "LambdaLR"

            #def scheduler_lambda_fn(x):
            #    return warmup_lr_lambda(x, self.optim_config)

            #self.optim_config["lr_lambda"] = scheduler_lambda_fn
            self.optim_config["lr_lambda"] = self.optim_config["decay_factor"]

        if self.scheduler_type == "Null":
            self.scheduler = None
        elif self.scheduler_type == "ReduceLROnPlateau":
            self.optim_config.setdefault("mode", "min")
            self.optim_config.setdefault("decay_factor", 0.5)
            self.optim_config.setdefault("patience", 20)
            self.optim_config.setdefault("threshold", 1e-3)
            self.optim_config.setdefault("cooldown", 0)
            self.optim_config.setdefault("min_lr", 0)
            self.optim_config.setdefault("eps", 1e-8)

            self.scheduler = SignAwareReduceLROnPlateau(
                optimizer,
                mode=self.optim_config["mode"],
                factor=self.optim_config["decay_factor"],
                patience=self.optim_config["patience"],
                threshold=self.optim_config["threshold"],
                cooldown=self.optim_config["cooldown"],
                min_lr=self.optim_config["min_lr"],
                eps=self.optim_config["eps"],
            )

        elif self.scheduler_type == "LinearWarmupCosineAnnealingLR":
            T_max = self.optim_config.get("fidelity_max_steps")
            if T_max is None:
                T_max = self.optim_config["max_steps"]
                if not self.silent:
                    print(f"Using max_steps for scheduler -> {T_max}")
            else:
                if not self.silent:
                    print(f"Using fidelity_max_steps for scheduler -> {T_max}")
            if self.optim_config["warmup_steps"] > 0:
                self.warmup_scheduler = warmup.ExponentialWarmup(
                    self.optimizer, warmup_period=self.optim_config["warmup_steps"],
                )
            self.scheduler = lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=T_max, eta_min=1e-7
            )

        else:
            self.scheduler = getattr(lr_scheduler, self.scheduler_type)
            scheduler_args = self.filter_kwargs(self.optim_config)
            self.scheduler = self.scheduler(optimizer, **scheduler_args)
        
    def step(self, metrics=None, epoch=None):
        if self.scheduler_type == "Null":
            return
        if self.scheduler_type == "ReduceLROnPlateau":
            if metrics is None:
                raise Exception("Validation set required for ReduceLROnPlateau.")
            self.scheduler.step(metrics)
        else:
            if self.warmup_scheduler:
                with self.warmup_scheduler.dampening():
                    self.scheduler.step(epoch)
            else:
                self.scheduler.step()

    def filter_kwargs(self, optim_config):
        # adapted from https://stackoverflow.com/questions/26515595/
        sig = inspect.signature(self.scheduler)
        filter_keys = [
            param.name
            for param in sig.parameters.values()
            if param.kind == param.POSITIONAL_OR_KEYWORD
        ]
        filter_keys.remove("optimizer")
        scheduler_args = {
            arg: optim_config[arg] for arg in optim_config if arg in filter_keys
        }
        return scheduler_args

    def get_lr(self):
        for group in self.optimizer.param_groups:
            return group["lr"]

    def state_dict(self):
        if self.scheduler is None:
            return None
        return self.scheduler.state_dict()

    def load_state_dict(self, model_ckpt):
        # scheduler_type=="Null": nothing to restore into, even if the checkpoint has state.
        if self.scheduler is None or model_ckpt is None:
            return None
        return self.scheduler.load_state_dict(model_ckpt)

        
