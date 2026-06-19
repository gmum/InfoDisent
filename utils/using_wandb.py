import argparse
from typing import Union

import wandb
from wandb.sdk.lib import RunDisabled
from wandb.sdk.wandb_run import Run


def init_wandb(args: argparse.Namespace) -> Union[Run, RunDisabled, None]:
    """
    Initializes Wandb with optimized settings and validation.

    Args:
        args (Namespace): Parsed command-line arguments.
            Should contain parameters such as:
                --wandb-project - the name of the project
                --wandb-entity - an entity is a username or team name where you're sending runs
                --wandb-run-name - a short display name for this run
                --wandb-dir - an absolute path to a directory where metadata will be stored
    Returns:
        wandb.Run: The initiated Wandb run.
    """
    # Initialize Wandb with optimized settings
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        config=vars(args),
        dir=args.wandb_dir,
        name=args.wandb_run_name,
        settings=wandb.Settings(start_method="fork"),
    )

    return run


def init_sweep(project_name, entity, sweep_config=None, save_sweep_id2=None):
    """Initializes a sweep in Wandb and optionally saves the sweep ID to a file.

    Args:
        project_name (str): The name of the Wandb project.
        entity (str, optional): The Wandb entity to associate the sweep with.
        sweep_config (dict, optional): Configuration for the sweep. Defaults to None.
        save_sweep_id2 (str, optional): Path to save the sweep ID to a file. Defaults to None.

    Returns:
        str: The sweep ID.
    """

    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name, entity=entity)
    print(f"Sweep ID: {sweep_id}")

    if save_sweep_id2 is not None:
        try:
            with open(save_sweep_id2, "w") as f:
                f.write(sweep_id)
            print(f"Sweep ID saved to '{save_sweep_id2}'")
        except Exception as e:
            print(f"Error saving sweep ID to file: {e}")

    return sweep_id


"""
def main(args):
    '''Main function to be used with wandb.agent, updating parameters based on sweep values.

    Args:
        args: A dictionary containing the arguments for the function.
              It will be updated with sweep parameters for each iteration.
    '''

    # Access and use sweep parameters
    opts = wandb.config
    for key, val in opts.items():
        setattr(args, key, val)

    run_name = opts.get("name")

    # ... (rest of your training/experiment code using the sweep parameters)


if __name__ == "__main__":
    # Initialize sweep (replace placeholders with your values)
    sweep_id = init_sweep(project_name="your-project", sweep_config=your_sweep_config)

    # Run sweep using wandb.agent
    wandb.agent(
        sweep_id=sweep_id,
        function=partial(main, args),
        count=args.sweep_count,
    )
"""
