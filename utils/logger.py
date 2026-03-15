from torch.utils.tensorboard import SummaryWriter


class Logger:

    def __init__(self, log_dir="logs/ddpg"):

        self.writer = SummaryWriter(log_dir, flush_secs=10)

    def log(self, key, value, step):

        self.writer.add_scalar(key, value, step)

    def close(self):

        self.writer.flush()
        self.writer.close()