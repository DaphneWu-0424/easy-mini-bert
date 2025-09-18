当train.py调用trainer.fit时， lightning框架内部会自动执行以下操作：
# Lightning 框架内部的近似逻辑
trainer是一个pl.Trainer实例

def fit(self, model, ...):
    # 将 Trainer 实例trainer与 model 关联
    model.trainer = self
    
    # 设置其他相关属性
    model.logger = self.logger
    model.global_step = ...  # 等其他属性
    
    # 开始训练循环
    self.train_loop.run()

self.trainer 属性是在训练开始前由 Lightning 框架自动注入到 LightningModule 实例中的:
在 trainer.fit() 调用时：Lightning 框架会将 trainer 实例分配给模型的 .trainer 属性
在训练过程中的各个阶段：框架会更新 global_step、current_epoch 等其他属性



多个trainer实例：
# 创建两个独立的训练系统
system1 = MySystem1()
system2 = MySystem2()

# 创建两个独立的 Trainer
trainer1 = pl.Trainer(max_epochs=10, ...)
trainer2 = pl.Trainer(max_epochs=20, ...)

# 分别训练
trainer1.fit(system1, dataloader1)
trainer2.fit(system2, dataloader2)

一个 Trainer 对应一个 LightningModule，而不是一个网络
一个 LightningModule 可以包含多个子网络，Trainer 会自动管理所有子网络
可以通过 configure_optimizers() 返回多个优化器，为不同网络配置不同的优化策略