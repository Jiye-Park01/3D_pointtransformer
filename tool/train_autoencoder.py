import os
import time
import random
import numpy as np
import logging
import argparse
import shutil
import sys
from io import StringIO

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.multiprocessing as mp
import torch.distributed as dist
import torch.optim.lr_scheduler as lr_scheduler
from tensorboardX import SummaryWriter
import matplotlib.pyplot as plt

from util import config
from util.autoencoder import AutoencoderDataset
from util.common_util import AverageMeter, find_free_port
from util.data_util import collate_fn
from util.chamfer_distance import ChamferDistance, ChamferDistanceWithHausdorff
from util import transform as t


class TeeOutput:
    """Capture both console and file output"""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log_file = open(filename, 'w', encoding='utf-8')
        
    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()
        
    def flush(self):
        self.terminal.flush()
        self.log_file.flush()
        
    def close(self):
        self.log_file.close()


def get_parser():
    parser = argparse.ArgumentParser(description='PyTorch Point Cloud Autoencoder')
    parser.add_argument('--config', type=str, default='config/autoencoder/autoencoder_pointtransformer_autoencoder.yaml', help='config file')
    parser.add_argument('opts', help='see config/autoencoder/autoencoder_pointtransformer_autoencoder.yaml for all options', default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()
    assert args.config is not None
    cfg = config.load_cfg_from_cfg_file(args.config)
    if args.opts is not None:
        cfg = config.merge_cfg_from_list(cfg, args.opts)
    return cfg


def get_logger():
    logger_name = "main-logger"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    fmt = "[%(asctime)s %(levelname)s %(filename)s line %(lineno)d %(process)d] %(message)s"
    console_handler.setFormatter(logging.Formatter(fmt))
    logger.addHandler(console_handler)
    
    # File handler (if save_path is available)
    if hasattr(args, 'save_path') and args.save_path:
        log_dir = os.path.join(args.save_path, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(os.path.join(log_dir, 'training.log'))
        file_handler.setFormatter(logging.Formatter(fmt))
        logger.addHandler(file_handler)
    
    return logger


def worker_init_fn(worker_id):
    random.seed(args.manual_seed + worker_id)


def main_process():
    return not args.multiprocessing_distributed or (args.multiprocessing_distributed and args.rank % args.ngpus_per_node == 0)


def main():
    args = get_parser()
    os.environ["CUDA_VISIBLE_DEVICES"] = ','.join(str(x) for x in args.train_gpu)

    if args.manual_seed is not None:
        random.seed(args.manual_seed)
        np.random.seed(args.manual_seed)
        torch.manual_seed(args.manual_seed)
        torch.cuda.manual_seed(args.manual_seed)
        torch.cuda.manual_seed_all(args.manual_seed)
        cudnn.benchmark = False
        cudnn.deterministic = True
    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])
    args.distributed = args.world_size > 1 or args.multiprocessing_distributed
    args.ngpus_per_node = len(args.train_gpu)
    if len(args.train_gpu) == 1:
        args.sync_bn = False
        args.distributed = False
        args.multiprocessing_distributed = False

    if args.data_name == 'autoencoder':
        AutoencoderDataset(split='train', data_root=args.data_root)
        AutoencoderDataset(split='val', data_root=args.data_root)
    else:
        raise NotImplementedError()
    if args.multiprocessing_distributed:
        port = find_free_port()
        args.dist_url = f"tcp://localhost:{port}"
        args.world_size = args.ngpus_per_node * args.world_size
        mp.spawn(main_worker, nprocs=args.ngpus_per_node, args=(args.ngpus_per_node, args))
    else:
        main_worker(args.train_gpu, args.ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, argss):
    global args, best_loss, patience_counter
    args, best_loss = argss, float('inf')
    
    # Early stopping variables
    patience = getattr(args, 'patience', 10)  # Default patience of 10 epochs
    min_delta = float(getattr(args, 'min_delta', 1e-4))  # Minimum improvement threshold
    patience_counter = 0
    
    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url, world_size=args.world_size, rank=args.rank)
    if args.multiprocessing_distributed:
        args.ngpus_per_node = len(args.train_gpu)
        args.batch_size = int(args.batch_size / args.ngpus_per_node)
        args.batch_size_val = int(args.batch_size_val / args.ngpus_per_node)
        args.workers = int((args.workers + args.ngpus_per_node - 1) / args.ngpus_per_node)
    if args.sync_bn:
        args.sync_bn = args.ngpus_per_node > 1
    else:
        args.sync_bn = False

    if main_process():
        global logger, writer
        logger = get_logger()
        writer = SummaryWriter(log_dir=os.path.join(args.save_path, 'tensorboard'))
        
        # Set up terminal output capture
        terminal_log_file = os.path.join(args.save_path, 'terminal_output.log')
        sys.stdout = TeeOutput(terminal_log_file)
        
        # Log training configuration
        logger.info("=" * 60)
        logger.info("AUTOENCODER TRAINING STARTED")
        logger.info("=" * 60)
        logger.info(f"Model Architecture: {args.arch}")
        logger.info(f"Data Root: {args.data_root}")
        logger.info(f"Batch Size: {args.batch_size} (per GPU)")
        logger.info(f"Learning Rate: {args.base_lr}")
        logger.info(f"Epochs: {args.epochs}")
        logger.info(f"Loss Type: {args.loss_type}")
        logger.info(f"Early Stopping Patience: {getattr(args, 'patience', 10)}")
        logger.info(f"Save Frequency: {args.save_freq}")
        logger.info(f"Save Path: {args.save_path}")
        logger.info("=" * 60)
        
        logger.info("=> creating model ...")
        logger.info("Classes: {}".format(args.classes))

    if args.arch == 'pointtransformer_seg_repro_with_decoder':
        from model.pointtransformer.pointtransformer_seg import pointtransformer_seg_repro_with_decoder as Model
    else:
        raise Exception('architecture not supported yet'.format(args.arch))

    model = Model(c=args.fea_dim, k=args.classes, num_points=2048, use_decoder=True)
    if main_process():
        logger.info(model)
        logger.info('#Model parameters: {}'.format(sum([x.nelement() for x in model.parameters()])))

    if args.sync_bn:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    if args.distributed:
        torch.cuda.set_device(gpu)
        args.batch_size = int(args.batch_size / args.ngpus_per_node)
        args.batch_size_val = int(args.batch_size_val / args.ngpus_per_node)
        args.workers = int((args.workers + args.ngpus_per_node - 1) / args.ngpus_per_node)
        model = torch.nn.parallel.DistributedDataParallel(model.cuda(), device_ids=[gpu])
    else:
        model = torch.nn.DataParallel(model.cuda())

    if args.weight:
        if os.path.isfile(args.weight):
            if main_process():
                logger.info("=> loading weight '{}'".format(args.weight))
            checkpoint = torch.load(args.weight)
            model_dict = {}
            state_dict = model.state_dict()
            for k, v in checkpoint['state_dict'].items():
                if k in state_dict:
                    model_dict[k] = v
            state_dict.update(model_dict)
            model.load_state_dict(state_dict)
            if main_process():
                logger.info("=> loaded weight '{}'".format(args.weight))
        else:
            if main_process():
                logger.info("=> no weight found at '{}'".format(args.weight))

    if args.resume:
        if os.path.isfile(args.resume):
            if main_process():
                logger.info("=> loading checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(args.resume, map_location=lambda storage, loc: storage.cuda())
            args.start_epoch = checkpoint['epoch']
            best_loss = checkpoint['best_loss']
            if not args.distributed:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.module.load_state_dict(checkpoint['state_dict'])
            if main_process():
                logger.info("=> loaded checkpoint '{}' (epoch {})".format(args.resume, checkpoint['epoch']))
        else:
            if main_process():
                logger.info("=> no checkpoint found at '{}'".format(args.resume))

    # Autoencoder loss function - select based on config
    loss_type = getattr(args, 'loss_type', 'chamfer')
    if loss_type == 'chamfer':
        criterion = ChamferDistance(reduction='mean')
    elif loss_type == 'chamfer_hausdorff':
        criterion = ChamferDistanceWithHausdorff(reduction='mean', alpha=0.1)
    elif loss_type == 'mse':
        criterion = nn.MSELoss()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
    if main_process():
        logger.info(f"Using loss function: {loss_type}")

    if args.distributed:
        optimizer = torch.optim.SGD(model.parameters(), args.base_lr, momentum=args.momentum, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), args.base_lr, momentum=args.momentum, weight_decay=args.weight_decay)

    if args.arch == 'pointtransformer_seg_repro_with_decoder':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=args.step_epoch, gamma=args.multiplier)
    else:
        raise Exception('architecture not supported yet'.format(args.arch))

    if args.data_name == 'autoencoder':
        train_transform = t.Compose([
            t.RandomRotate(angle=[0, 0, 1]),
            t.RandomScale(scale=[0.9, 1.1]),
            t.RandomShift(shift=[0.2, 0.2, 0]),
            t.RandomFlip(p=0.5),
            t.RandomJitter(sigma=0.01, clip=0.05),
            t.ToTensor()
        ])
        val_transform = t.Compose([
            t.ToTensor()
        ])
        train_data = AutoencoderDataset(split='train', data_root=args.data_root, transform=train_transform, loop=args.loop)
        val_data = AutoencoderDataset(split='val', data_root=args.data_root, transform=val_transform, loop=1)
    else:
        raise NotImplementedError()

    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_data)
    else:
        train_sampler = None

    train_loader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=(train_sampler is None), num_workers=args.workers, pin_memory=True, sampler=train_sampler, drop_last=True, collate_fn=collate_fn)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=args.batch_size_val, shuffle=False, num_workers=args.test_workers, pin_memory=True, collate_fn=collate_fn)

    if main_process():
        logger.info("args = {}".format(args))
        logger.info("train_dataset {} test_dataset {}".format(train_data.__len__(), val_data.__len__()))

    train_losses = []
    train_mses = []
    val_losses = []
    val_mses = []

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)

        loss_train, mse_train = train(train_loader, model, criterion, optimizer, epoch)
        
        # Collect training metrics for plotting
        train_losses.append(loss_train)
        train_mses.append(mse_train)
        
        if args.evaluate and (epoch % args.eval_freq == 0 or (args.epochs - 1) == epoch):
            loss_val, mse_val = validate(val_loader, model, criterion)
            
            # Collect validation metrics for plotting
            val_losses.append(loss_val)
            val_mses.append(mse_val)
            
            if main_process():
                writer.add_scalar('loss_val', loss_val, epoch)
                writer.add_scalar('mse_val', mse_val, epoch)
                
                # Update best loss and check for early stopping
                is_best = loss_val < (best_loss - min_delta)  # Only consider improvement if it's significant
                if is_best:
                    best_loss = loss_val
                    patience_counter = 0  # Reset patience counter on improvement
                    if main_process():
                        logger.info(f'New best validation loss: {best_loss:.6f}')
                else:
                    patience_counter += 1
                    if main_process():
                        logger.info(f'No improvement for {patience_counter} epochs. Best loss: {best_loss:.6f}')
                
                # Check for early stopping
                if patience_counter >= patience:
                    if main_process():
                        logger.info(f"Early stopping triggered! No improvement for {patience} epochs.")
                        logger.info(f"Best validation loss: {best_loss:.6f}")
                    break

        scheduler.step()
        if main_process():
            writer.add_scalar('loss_train', loss_train, epoch)
            writer.add_scalar('mse_train', mse_train, epoch)
            writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)
            
            # Save checkpoint
            if (epoch % args.save_freq == 0) or (epoch == args.epochs - 1):
                # Create save directory if it doesn't exist
                save_dir = os.path.join(args.save_path, 'model')
                os.makedirs(save_dir, exist_ok=True)
                
                filename = os.path.join(save_dir, 'model_last.pth')
                logger.info('Saving checkpoint to: ' + filename)
                torch.save({
                    'epoch': epoch,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_loss': best_loss,
                    'is_best': is_best if 'is_best' in locals() else False
                }, filename)
                
                # Save best model
                if 'is_best' in locals() and is_best:
                    logger.info('Best validation loss updated to: {:.4f}'.format(best_loss))
                    shutil.copyfile(filename, os.path.join(save_dir, 'model_best.pth'))
            
            logger.info('===>Training done!\nBest Loss: %.3f' % (best_loss))

    if main_process():
        writer.close()
        logger.info('==>Training done!\nBest Loss: %.3f' % (best_loss))

    # Plot training results
    plot_path = plot_training_results(train_losses, train_mses, val_losses, val_mses, args.save_path)
    logger.info(f"Training curves plot saved to: {plot_path}")
    
    # Final summary
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETED")
    logger.info("=" * 60)
    logger.info(f"Best Validation Loss: {best_loss:.6f}")
    logger.info(f"Total Epochs Trained: {len(train_losses)}")
    if val_losses:
        logger.info(f"Final Validation Loss: {val_losses[-1]:.6f}")
        logger.info(f"Final Validation MSE: {val_mses[-1]:.6f}")
    logger.info(f"Best model saved to: {os.path.join(args.save_path, 'model/model_best.pth')}")
    logger.info(f"Training curves saved to: {plot_path}")
    logger.info("=" * 60)
    
    # Restore stdout
    if main_process():
        sys.stdout.close()
        sys.stdout = sys.__stdout__


def train(train_loader, model, criterion, optimizer, epoch):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    loss_meter = AverageMeter()
    mse_meter = AverageMeter()

    model.train()
    end = time.time()
    max_iter = args.epochs * len(train_loader)
    for i, (coord, feat, target, offset) in enumerate(train_loader):
        data_time.update(time.time() - end)
        coord, feat, target, offset = coord.cuda(non_blocking=True), feat.cuda(non_blocking=True), target.cuda(non_blocking=True), offset.cuda(non_blocking=True)
        
        # Autoencoder forward pass
        output = model([coord, feat, offset])
        reconstructed_points = output['reconstructed_points']  # [B, num_points, 3]
        
        # Reshape input coordinates to match reconstructed points
        batch_size = offset.shape[0]
        input_points = []
        start_idx = 0
        for end_idx in offset:
            batch_coords = coord[start_idx:end_idx]  # [Ni, 3]
            # Pad or sample to match reconstructed_points size
            if batch_coords.shape[0] < reconstructed_points.shape[1]:
                # Pad with zeros
                pad_size = reconstructed_points.shape[1] - batch_coords.shape[0]
                padding = torch.zeros(pad_size, 3, device=batch_coords.device)
                batch_coords = torch.cat([batch_coords, padding], dim=0)
            else:
                # Sample randomly
                indices = torch.randperm(batch_coords.shape[0])[:reconstructed_points.shape[1]]
                batch_coords = batch_coords[indices]
            input_points.append(batch_coords)
            start_idx = end_idx
        
        input_points = torch.stack(input_points, dim=0)  # [B, num_points, 3]
        
        # Calculate reconstruction loss using Chamfer Distance
        loss = criterion(reconstructed_points, input_points)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        n = coord.size(0)
        if args.multiprocessing_distributed:
            loss *= n
            count = target.new_tensor([n], dtype=torch.long)
            dist.all_reduce(loss), dist.all_reduce(count)
            n = count.item()
            loss /= n

        # Also calculate MSE for monitoring
        mse = torch.mean((reconstructed_points - input_points) ** 2)
        loss_meter.update(loss.item(), n)
        mse_meter.update(mse.item(), n)
        batch_time.update(time.time() - end)
        end = time.time()

        current_iter = epoch * len(train_loader) + i + 1
        remain_iter = max_iter - current_iter
        remain_time = remain_iter * batch_time.avg
        t_m, t_s = divmod(remain_time, 60)
        t_h, t_m = divmod(t_m, 60)
        remain_time = '{:02d}:{:02d}:{:02d}'.format(int(t_h), int(t_m), int(t_s))

        if (i + 1) % args.print_freq == 0 and main_process():
            logger.info('Epoch: [{}/{}][{}/{}] '
                        'Data {data_time.val:.3f} ({data_time.avg:.3f}) '
                        'Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) '
                        'Remain {remain_time} '
                        'Loss {loss_meter.val:.4f} '
                        'MSE {mse_meter.val:.4f}.'.format(epoch+1, args.epochs, i + 1, len(train_loader),
                                                          batch_time=batch_time, data_time=data_time,
                                                          remain_time=remain_time,
                                                          loss_meter=loss_meter,
                                                          mse_meter=mse_meter))

    return loss_meter.avg, mse_meter.avg


def plot_training_results(train_losses, train_mses, val_losses, val_mses, save_path):
    """Plot training and validation losses and MSEs"""
    epochs = range(1, len(train_losses) + 1)
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot losses
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    if val_losses:
        ax1.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Plot MSEs
    ax2.plot(epochs, train_mses, 'b-', label='Train MSE', linewidth=2)
    if val_mses:
        ax2.plot(epochs, val_mses, 'r-', label='Validation MSE', linewidth=2)
    ax2.set_title('Training and Validation MSE', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('MSE', fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(save_path, 'training_curves.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return plot_path


def validate(val_loader, model, criterion):
    if main_process():
        logger.info('>>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>')
    batch_time = AverageMeter()
    data_time = AverageMeter()
    loss_meter = AverageMeter()
    mse_meter = AverageMeter()

    model.eval()
    end = time.time()
    for i, (coord, feat, target, offset) in enumerate(val_loader):
        data_time.update(time.time() - end)
        coord, feat, target, offset = coord.cuda(non_blocking=True), feat.cuda(non_blocking=True), target.cuda(non_blocking=True), offset.cuda(non_blocking=True)
        
        with torch.no_grad():
            output = model([coord, feat, offset])
            reconstructed_points = output['reconstructed_points']
            
            # Reshape input coordinates
            batch_size = offset.shape[0]
            input_points = []
            start_idx = 0
            for end_idx in offset:
                batch_coords = coord[start_idx:end_idx]
                if batch_coords.shape[0] < reconstructed_points.shape[1]:
                    pad_size = reconstructed_points.shape[1] - batch_coords.shape[0]
                    padding = torch.zeros(pad_size, 3, device=batch_coords.device)
                    batch_coords = torch.cat([batch_coords, padding], dim=0)
                else:
                    indices = torch.randperm(batch_coords.shape[0])[:reconstructed_points.shape[1]]
                    batch_coords = batch_coords[indices]
                input_points.append(batch_coords)
                start_idx = end_idx
            
            input_points = torch.stack(input_points, dim=0)
            loss = criterion(reconstructed_points, input_points)
            # Also calculate MSE for monitoring
            mse = torch.mean((reconstructed_points - input_points) ** 2)

        n = coord.size(0)
        if args.multiprocessing_distributed:
            loss *= n
            count = target.new_tensor([n], dtype=torch.long)
            dist.all_reduce(loss), dist.all_reduce(count)
            n = count.item()
            loss /= n

        loss_meter.update(loss.item(), n)
        mse_meter.update(mse.item(), n)
        batch_time.update(time.time() - end)
        end = time.time()

        if (i + 1) % args.print_freq == 0 and main_process():
            logger.info('Test: [{}/{}] '
                        'Data {data_time.val:.3f} ({data_time.avg:.3f}) '
                        'Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) '
                        'Loss {loss_meter.val:.4f} '
                        'MSE {mse_meter.val:.4f}.'.format(i + 1, len(val_loader),
                                                          data_time=data_time,
                                                          batch_time=batch_time,
                                                          loss_meter=loss_meter,
                                                          mse_meter=mse_meter))

    if main_process():
        logger.info('Test result: Loss {:.4f}, MSE {:.4f}.'.format(loss_meter.avg, mse_meter.avg))
    return loss_meter.avg, mse_meter.avg


if __name__ == '__main__':
    main() 