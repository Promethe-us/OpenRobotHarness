"""Standard XPolicyLab environment bridge: observations/actions only; scoring stays in the client."""


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)
            actions = model_client.call(func_name="get_action")
            while not actions and not TASK_ENV.is_episode_end():
                actions = model_client.call(func_name="get_action")
            for action in actions:
                TASK_ENV.take_action(action)
                if TASK_ENV.is_episode_end():
                    break
    except BaseException:
        try:
            model_client.call(func_name="trial_end", obs={"aborted": True, "ended_by_env": False})
        except Exception:
            pass
        raise
    else:
        model_client.call(func_name="trial_end", obs={})


def eval_one_episode_batch(TASK_ENV, model_client):
    if int(TASK_ENV.num_envs) != 1:
        raise ValueError("One environment per policy server is supported")
    eval_one_episode(TASK_ENV, model_client)
