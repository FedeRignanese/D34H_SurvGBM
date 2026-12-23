import copy


class EarlyStopping:
    """
    Evaluate validation metrics and determine if early stopping should occur.

    Args:
        val_metrics (dict): Dictionary containing validation metric values.
        model (torch.nn.Module): The model whose checkpoint should be saved.
        checkpoint_path (str): Path where the best model checkpoint should be saved.

    Returns:
        None. Updates internal state and sets self.stop_training if early stopping criteria are met.
    """
    def __init__(self, patience:int=5, delta:float=0.0, metrics:list=None, directions:list=None, metrics_and_directions:dict=None, logger=None):
        
        if metrics_and_directions is None:
            if metrics is None or directions is None:
                raise ValueError("Either 'metrics' and 'directions' or 'metrics_and_directions' must be provided.")
            else:
                if len(metrics) != len(directions):
                    raise ValueError("metrics_to_monitor and directions must have the same length.")
                self.metrics_and_directions = {metric: direction for metric, direction in zip(metrics, directions)}
        else:
            self.metrics_and_directions = metrics_and_directions

        self.patience = patience
        self.delta = delta
        self.counters = {metric: 0 for metric in self.metrics_and_directions}  # Individual patience counters
        self.best_metrics = {metric: (float('-inf') if direction == 'maximize' else float('inf')) 
                              for metric, direction in self.metrics_and_directions.items()}
        self.best_model = None
        self.stop_training = False
        self.logger = logger

    def __call__(self, val_metrics:dict, model:object, checkpoint_path:str=None):
        # Make sure all metrics provided in input are supported by the class
        # assert val_metrics.keys().issubset(self.metrics_and_directions.keys()), "Not all keys in val_metrics are present in metrics_and_directions"
        assert all(k in self.metrics_and_directions for k in val_metrics), "Not all keys in val_metrics are present in metrics_and_directions"

        stop_flags = []     # List to track whether each metric has exceeded patience
        for metric, direction in self.metrics_and_directions.items():
            improvement = (val_metrics[metric] > self.best_metrics[metric] + self.delta) if direction == 'maximize' else (val_metrics[metric] < self.best_metrics[metric] - self.delta)

            if improvement:
                # Update best metric value and reset patience counter
                self.best_metrics[metric] = val_metrics[metric]
                self.counters[metric] = 0
                self.best_model = copy.deepcopy(model.state_dict())
                # # Only save the model f it hasn’t been set yet or if it has improved (instead of copying every time)
                # if self.best_model is None:
                #     self.best_model = model.state_dict().copy()  # Save model the first time
                # else:
                #     # Save model if there has been an improvement different from the last one.
                #     if self.best_metrics[metric] != val_metrics[metric]:  
                #         self.best_model = model.state_dict().copy()
            else:
                # Increment patience counter since no improvement was found
                self.counters[metric] += 1
                if self.logger:
                    self.logger.info(f"EarlyStopping counter for {metric}: {self.counters[metric]} / {self.patience}")
                else:
                    print(f"EarlyStopping counter for {metric}: {self.counters[metric]} / {self.patience}")
            # Check if patience limit has been reached for this metric
            stop_flags.append(self.counters[metric] >= self.patience)
        
        # If all metrics have exceeded patience, trigger early stopping
        self.stop_training = all(stop_flags)