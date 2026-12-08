# -*- coding: utf-8 -*-
"""Native Windows GUI for the G431 + external MCP4728 firmware."""
import argparse
from collections import deque
import json
from pathlib import Path
import queue
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from protocol import AXES, ZERO, target_voltage
from transport import SerialWorker

DEMO = '离线演示（不连接硬件）'
STATES = {'handshake':'正在确认MCU回中', 'ready':'已回中 / 未使能', 'arming':'等待使能确认',
          'armed':'已使能 / 可以控制', 'stopping':'正在停止回中', 'fault':'未就绪 / 请检查日志'}

class App(tk.Tk):
    def __init__(self, demo=False):
        super().__init__()
        self.title('STM32G431 四路遥控测试 — 铲臂D / 铲斗C 修正版')
        screen_w,screen_h=self.winfo_screenwidth(),self.winfo_screenheight()
        factor=min(float(self.tk.call('tk','scaling'))/(96/72),
                   (screen_w-80)/1460,(screen_h-100)/940)
        factor=max(.7,factor)
        self.tk.call('tk','scaling',(96/72)*factor)
        width = min(round(1460*factor),screen_w-80)
        height = min(round(940*factor),screen_h-100)
        self.geometry(f'{width}x{height}')
        self.minsize(min(round(1180*factor),width), min(round(780*factor),height))
        self.option_add('*Font', ('Microsoft YaHei UI', 10))
        style = ttk.Style(self)
        if 'vista' in style.theme_names(): style.theme_use('vista')
        style.configure('TLabelframe.Label', font=('Microsoft YaHei UI',10,'bold'))
        style.configure('Stop.TButton', font=('Microsoft YaHei UI',11,'bold'), foreground='#aa1e1e')
        style.configure('Green.Horizontal.TProgressbar', background='#12a648')
        self.worker = None
        self.reconnect_pending = False
        self.closing = False
        self.values = [0,0,0,0]
        self.inputs = []
        self.scales = []
        self.axis_labels = []
        self.voltage_labels = []
        self.voltage_bars = []
        self.editing = False
        self.device_state = 'disconnected'
        self.last_snapshot = {}
        self.tx_total = 0
        self.motion_total = 0
        self.motion_times = deque()
        self.ack_time = None
        self.last_ack_text = '—'
        self.log_lines = 0
        self.draw_values = None
        self.canvas_keys = [None,None]
        self.button_state = None
        self.last_status_draw = 0.0
        self._build()
        self.refresh_ports()
        self.protocol('WM_DELETE_WINDOW', self.on_close)
        self.bind('<Escape>', lambda event: self.stop())
        self.bind('<space>', lambda event: self.stop())
        self.after(40,self.poll)
        self.after(100,self.draw)
        self.log('准备就绪：选择串口并连接，然后点击“使能”。')
        self.log('对应现有 G431_USB_CDC_Integrated 固件；0 / 1.6 / 约3.3V。')
        self.log('实车映射：铲臂=D/第9脚，铲斗=C/第8脚；发送SET时交换并反转末两项，无需重新烧录。')
        if demo:
            self.port_var.set(DEMO)
            self.after(100,self.toggle_connect)

    def _build(self):
        top=ttk.LabelFrame(self,text='串口',padding=8)
        top.pack(fill='x',padx=10,pady=(8,4))
        ttk.Label(top,text='串口：').grid(row=0,column=0)
        self.port_var=tk.StringVar()
        self.port_box=ttk.Combobox(top,textvariable=self.port_var,state='readonly',width=26)
        self.port_box.grid(row=0,column=1,padx=4)
        ttk.Button(top,text='刷新',command=self.refresh_ports,width=7).grid(row=0,column=2,padx=4)
        ttk.Label(top,text='115200 / 8N1').grid(row=0,column=3,padx=10)
        self.connect_btn=ttk.Button(top,text='连接',command=self.toggle_connect,width=9)
        self.connect_btn.grid(row=0,column=4,padx=4)
        ttk.Button(top,text='重连',command=self.reconnect,width=7).grid(row=0,column=5,padx=4)
        self.link_var=tk.StringVar(value='未连接')
        self.link_label=ttk.Label(top,textvariable=self.link_var,foreground='#666666')
        self.link_label.grid(row=0,column=6,padx=10,sticky='w')
        top.columnconfigure(6,weight=1)
        self.ack_var=tk.StringVar(value='MCU应答：—')
        ttk.Label(top,textvariable=self.ack_var).grid(row=1,column=0,columnspan=7,sticky='w',pady=(6,0))
        self.mode_var=tk.StringVar(value='真实串口模式；不会自动连接或使能')
        ttk.Label(top,textvariable=self.mode_var,foreground='#8b5a13').grid(row=1,column=7,sticky='e')

        body=ttk.Frame(self)
        body.pack(fill='both',expand=True,padx=10,pady=4)
        body.columnconfigure(0,weight=53,uniform='body')
        body.columnconfigure(1,weight=47,uniform='body')
        body.rowconfigure(0,weight=1)
        left=ttk.LabelFrame(body,text='控制',padding=8)
        left.grid(row=0,column=0,sticky='nsew',padx=(0,6))
        right=ttk.LabelFrame(body,text='可视化与应答',padding=8)
        right.grid(row=0,column=1,sticky='nsew')
        left.columnconfigure(0,weight=1)
        left.rowconfigure(0,weight=1)
        axes=ttk.Frame(left)
        axes.grid(row=0,column=0,sticky='nsew')
        for r in range(2): axes.rowconfigure(r,weight=1)
        for c in range(2): axes.columnconfigure(c,weight=1,uniform='axes')
        for i,axis in enumerate(AXES): self._axis(axes,i,axis)

        presets=ttk.LabelFrame(left,text='预设（其余轴回中）',padding=6)
        presets.grid(row=1,column=0,sticky='ew',pady=(8,0))
        amp=ttk.Frame(presets); amp.grid(row=0,column=0,columnspan=5,sticky='w',pady=(0,5))
        ttk.Label(amp,text='预设幅度：').pack(side='left')
        self.amplitude=tk.StringVar(value='300')
        ttk.Spinbox(amp,from_=0,to=1000,increment=100,width=7,textvariable=self.amplitude).pack(side='left')
        ttk.Label(amp,text=' 0～1000；1000为最大幅度').pack(side='left')
        actions=[('前进',(1,0,0,0)),('后退',(-1,0,0,0)),('左转',(0,-1,0,0)),('右转',(0,1,0,0)),
                 ('四路回中',ZERO),('铲臂上升',(0,0,1,0)),('铲臂下降',(0,0,-1,0)),
                 ('铲斗装载',(0,0,0,1)),('铲斗卸载',(0,0,0,-1)),('前进+左转',(1,-1,0,0))]
        for i,(text,vector) in enumerate(actions):
            ttk.Button(presets,text=text,command=lambda v=vector:self.preset(v)).grid(row=1+i//5,column=i%5,sticky='ew',padx=2,pady=3)
        for i in range(5): presets.columnconfigure(i,weight=1)

        sending=ttk.LabelFrame(left,text='发送',padding=8)
        sending.grid(row=2,column=0,sticky='ew',pady=(8,0))
        self.continuous=tk.BooleanVar(value=True)
        ttk.Checkbutton(sending,text='连续发送（保持输出）',variable=self.continuous,command=self.options_changed).grid(row=0,column=0,columnspan=2,sticky='w')
        ttk.Label(sending,text='周期(ms)：').grid(row=0,column=2,padx=(5,0))
        self.period=tk.StringVar(value='50')
        period=ttk.Spinbox(sending,from_=20,to=200,increment=10,width=7,textvariable=self.period,command=self.options_changed)
        period.grid(row=0,column=3)
        period.bind('<Return>',lambda e:self.options_changed())
        period.bind('<FocusOut>',lambda e:self.options_changed())
        self.stats_var=tk.StringVar(value='TX运动：0帧 | 0帧/秒 | MCU确认：0帧')
        ttk.Label(sending,textvariable=self.stats_var).grid(row=1,column=0,columnspan=4,sticky='w',pady=6)
        self.arm_btn=ttk.Button(sending,text='使能 ARM',command=self.arm)
        self.arm_btn.grid(row=2,column=0,sticky='ew',padx=2)
        self.once_btn=ttk.Button(sending,text='立即发送一帧',command=self.once)
        self.once_btn.grid(row=2,column=1,sticky='ew',padx=2)
        ttk.Button(sending,text='查询MCU',command=self.query).grid(row=2,column=2,sticky='ew',padx=2)
        ttk.Button(sending,text='停止回中 / 取消使能',style='Stop.TButton',command=self.stop).grid(row=2,column=3,sticky='ew',padx=2)
        for i in range(4): sending.columnconfigure(i,weight=1)
        self.log_hex=tk.BooleanVar(value=False)
        ttk.Checkbutton(sending,text='记录每帧文本与HEX',variable=self.log_hex).grid(row=3,column=0,columnspan=2,sticky='w',pady=(6,0))
        ttk.Label(sending,text='Space / Esc：停止回中').grid(row=3,column=2,columnspan=2,sticky='e')
        ttk.Label(left,text='数值框按回车应用。未使能时只预览；单帧模式500ms无有效指令后回中。',wraplength=650,foreground='#555555').grid(row=3,column=0,sticky='w',pady=(7,0))

        voltage=ttk.LabelFrame(right,text='DAC目标电压（估算，非实测）',padding=8)
        voltage.pack(fill='x')
        for i,axis in enumerate(AXES):
            frame=ttk.Frame(voltage)
            frame.grid(row=i//2,column=i%2,sticky='ew',padx=5,pady=4)
            label=ttk.Label(frame,text='')
            label.pack(anchor='w')
            bar=ttk.Progressbar(frame,maximum=3.3,style='Green.Horizontal.TProgressbar')
            bar.pack(fill='x',pady=(4,1))
            self.voltage_labels.append(label); self.voltage_bars.append(bar)
        for i in range(2): voltage.columnconfigure(i,weight=1,uniform='volt')
        ttk.Label(voltage,text='0V                          中位1.600V                          约3.3V',anchor='center').grid(row=2,column=0,columnspan=2,sticky='ew',pady=(3,0))
        self.codes_var=tk.StringVar(value='MCU最近确认码值：—')
        ttk.Label(voltage,textvariable=self.codes_var,wraplength=560).grid(row=3,column=0,columnspan=2,sticky='w',pady=(6,0))

        views=ttk.Frame(right); views.pack(fill='both',expand=True,pady=8)
        views.columnconfigure(0,weight=1,uniform='view'); views.columnconfigure(1,weight=1,uniform='view')
        views.rowconfigure(0,weight=1)
        self.canvases=[]
        for i,title in enumerate(('车辆前后 / 转向指令','铲臂 / 铲斗指令')):
            box=ttk.LabelFrame(views,text=title,padding=3)
            box.grid(row=0,column=i,sticky='nsew',padx=(0,5) if i==0 else (5,0))
            canvas=tk.Canvas(box,background='white',highlightthickness=1,highlightbackground='#cccccc',width=250,height=225)
            canvas.pack(fill='both',expand=True)
            self.canvases.append(canvas)
        logbox=ttk.LabelFrame(right,text='日志',padding=5)
        logbox.pack(fill='both',expand=True)
        buttons=ttk.Frame(logbox); buttons.pack(fill='x')
        ttk.Button(buttons,text='清空',command=self.clear_log,width=7).pack(side='right',padx=3)
        ttk.Button(buttons,text='保存日志',command=self.save_log,width=10).pack(side='right')
        self.logbox=tk.Text(logbox,height=8,wrap='word',font=('Microsoft YaHei UI',9),state='disabled')
        scroll=ttk.Scrollbar(logbox,command=self.logbox.yview)
        self.logbox.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y'); self.logbox.pack(fill='both',expand=True,pady=(4,0))
        self._buttons()

    def _axis(self,parent,i,axis):
        name,title,pin,neg,pos,_=axis
        box=ttk.LabelFrame(parent,text=f'{title} · {pin}',padding=7)
        box.grid(row=i//2,column=i%2,sticky='nsew',padx=4,pady=4)
        label=ttk.Label(box,text='')
        label.pack(anchor='w'); self.axis_labels.append(label)
        scale=tk.Scale(box,from_=-1000,to=1000,orient='horizontal',showvalue=False,
                       resolution=1,command=lambda val,j=i:self.slider(j,val),length=280)
        scale.pack(fill='x',pady=6); self.scales.append(scale)
        row=ttk.Frame(box); row.pack(fill='x')
        ttk.Label(row,text=f'← {neg}').pack(side='left')
        ttk.Label(row,text=f'{pos} →').pack(side='right')
        ttk.Label(row,text='中位',anchor='center').pack(fill='x')
        row=ttk.Frame(box); row.pack(pady=(8,0))
        var=tk.StringVar(value='0'); self.inputs.append(var)
        spin=ttk.Spinbox(row,from_=-1000,to=1000,increment=10,textvariable=var,width=8,
                         command=lambda j=i:self.commit(j))
        spin.pack(side='left',padx=3)
        spin.bind('<Return>',lambda e,j=i:self.commit(j))
        spin.bind('<FocusOut>',lambda e,j=i:self.commit(j))
        ttk.Button(row,text='回中',width=6,command=lambda j=i:self.axis_zero(j)).pack(side='left',padx=3)

    def refresh_ports(self):
        import serial.tools.list_ports
        try:
            ports=sorted(p.device for p in serial.tools.list_ports.comports())
        except Exception as exc:
            ports=[]
            if hasattr(self,'logbox'): self.log(f'枚举串口失败：{exc}')
        self.port_box['values']=ports+[DEMO]
        if self.port_var.get() not in ports+[DEMO]:
            self.port_var.set(ports[0] if ports else '')

    def _buttons(self):
        if self.button_state==self.device_state: return
        self.button_state=self.device_state
        self.arm_btn.configure(state='normal' if self.device_state=='ready' else 'disabled')
        self.once_btn.configure(state='normal' if self.device_state=='armed' else 'disabled')

    def toggle_connect(self):
        if self.worker is not None:
            self.worker.shutdown()
            self.connect_btn.configure(state='disabled')
            self.link_var.set('正在停止并断开…')
            return
        port=self.port_var.get()
        if not port:
            self.log('没有可用串口，请连接目标板Type-C数据线后刷新。')
            return
        self.set_values(ZERO)
        self.tx_total=self.motion_total=0
        self.motion_times.clear()
        self.ack_time=None
        self.device_state='handshake'
        self.worker=SerialWorker(port,demo=port==DEMO)
        self.options_changed()
        self.worker.start()
        self.port_box.configure(state='disabled')
        self.connect_btn.configure(text='断开')
        self.mode_var.set('离线演示：全部应答为模拟，不连接硬件' if port==DEMO else '真实串口模式 · 连接后先确认回中')
        self.log(f'开始连接：{port}，115200 / 8N1。')
        self._buttons()

    def reconnect(self):
        if self.worker:
            self.reconnect_pending=True
            self.worker.shutdown()
        else:
            self.toggle_connect()

    def arm(self):
        if self.worker and self.device_state=='ready':
            self.set_values(ZERO)
            self.worker.request('arm')
            self.device_state='arming'
            self._buttons()
            self.log('请求使能；先保持四路中位。')

    def stop(self):
        self.set_values(ZERO)
        if self.worker:
            self.worker.request('stop')
            self.device_state='stopping'
        self.log('停止：四路回中，取消使能。')
        self._buttons()
        return 'break'

    def once(self):
        if self.worker and self.device_state=='armed': self.worker.request('once')

    def query(self):
        if self.worker: self.worker.request('status')
        else: self.log('请先连接串口。')

    def slider(self,i,value):
        if self.editing: return
        self.values[i]=max(-1000,min(1000,round(float(value))))
        self.inputs[i].set(str(self.values[i]))
        self.push_target()

    def commit(self,i):
        try:
            v=int(self.inputs[i].get())
            if not -1000<=v<=1000: raise ValueError
        except ValueError:
            self.inputs[i].set(str(self.values[i]))
            self.log('输入无效：每轴应为-1000～1000的整数。')
            return
        values=self.values.copy(); values[i]=v
        self.set_values(values)

    def axis_zero(self,i):
        values=self.values.copy(); values[i]=0
        self.set_values(values)

    def set_values(self,values):
        self.editing=True
        self.values=list(values)
        for i,v in enumerate(values):
            if self.inputs[i].get()!=str(v): self.inputs[i].set(str(v))
            if self.scales[i].get()!=v: self.scales[i].set(v)
        self.editing=False
        self.push_target()

    def push_target(self):
        if self.worker: self.worker.update(target=tuple(self.values))

    def preset(self,vector):
        try:
            a=int(self.amplitude.get())
            if not 0<=a<=1000: raise ValueError
        except ValueError:
            self.log('预设幅度必须是0～1000整数。'); return
        self.set_values(tuple(v*a for v in vector))

    def options_changed(self):
        try:
            period=int(self.period.get())
            if not 20<=period<=200: raise ValueError
        except ValueError:
            self.period.set('50'); period=50
            self.log('周期已恢复为50ms；允许20～200ms。')
        if self.worker: self.worker.update(continuous=self.continuous.get(),period_ms=period)

    def poll(self):
        if self.worker:
            self.worker.update()  # UI heartbeat, independent of target changes.
            for _ in range(200):
                try: kind,data=self.worker.messages.get_nowait()
                except queue.Empty: break
                if kind=='state':
                    self.last_snapshot=data
                    self.device_state=data['state']
                    self.motion_total=data['motion_count']
                    self.ack_time=data['last_ack']
                    self.last_ack_text=data['last_line']
                    codes=data['ack_codes'] if data['output_known'] else None
                    code_text='MCU最近确认码值：'+(', '.join(f'{chr(65+i)}={v}' for i,v in enumerate(codes)) if codes else '未知 / 未确认')
                    if self.codes_var.get()!=code_text: self.codes_var.set(code_text)
                    self._buttons()
                elif kind=='tx':
                    self.tx_total+=1
                    if data.startswith(b'SET '): self.motion_times.append(time.monotonic())
                    if self.log_hex.get(): self.log('TX '+data.decode('ascii').strip()+' | '+data.hex(' ').upper())
                elif kind=='rx': self.log('RX '+data)
                elif kind=='reset':
                    self.set_values(ZERO)
                    self.log(data)
                elif kind=='opened': self.log('串口已打开，等待MCU确认。')
                elif kind=='close_result': self.log(data)
                elif kind=='error':
                    self.device_state='fault'
                    self.log('连接错误：'+data)
                    self.set_values(ZERO)
                elif kind=='closed':
                    self.worker=None
                    self.device_state='disconnected'
                    self.last_snapshot={}
                    self.codes_var.set('MCU最近确认码值：已断开，当前输出未知')
                    self.set_values(ZERO)
                    self.connect_btn.configure(text='连接',state='normal')
                    self.port_box.configure(state='readonly')
                    self.log('连接已关闭；已尝试发送STOP。')
                    self._buttons()
                    if self.reconnect_pending and not self.closing:
                        self.reconnect_pending=False
                        self.after(100,self.toggle_connect)
                    break
                if self.worker: self.worker.update()
        now=time.monotonic()
        while self.motion_times and now-self.motion_times[0]>1: self.motion_times.popleft()
        ack_count=self.last_snapshot.get('ack_count',0)
        if now-self.last_status_draw>=.25:
            self.last_status_draw=now
            self.stats_var.set(f'TX运动：{self.motion_total}帧 | {len(self.motion_times)}帧/秒 | MCU确认：{ack_count}帧')
            self.link_var.set(STATES.get(self.device_state,'未连接'))
            self.link_label.configure(foreground='#16803a' if self.device_state=='armed' else '#b36316' if self.device_state=='fault' else '#555555')
            age=f'（{int((now-self.ack_time)*1000)}ms前）' if self.ack_time is not None else ''
            prefix='模拟应答' if self.worker and self.worker.demo else 'MCU应答'
            self.ack_var.set(f'{prefix}：{self.last_ack_text[:90]} {age}')
        if not self.closing: self.after(40,self.poll)

    def draw(self):
        if tuple(self.values)!=self.draw_values:
            self.draw_values=tuple(self.values)
            for i,axis in enumerate(AXES):
                v=self.values[i]
                action=axis[4] if v>0 else axis[3] if v<0 else '中位'
                self.axis_labels[i].configure(text=f'{axis[0]} = {v:+d}   {action}')
                voltage=target_voltage(i,v)
                self.voltage_labels[i].configure(text=f'{axis[2]}：{voltage:.3f} V  {action}')
                self.voltage_bars[i]['value']=voltage
                if self.worker: self.worker.update()
        pairs=[(self.values[1],self.values[0],('前','后','左','右')),
               (self.values[3],self.values[2],('上升','下降','卸载','装载'))]
        for index,(canvas,(x,y,labels)) in enumerate(zip(self.canvases,pairs)):
            w,h=canvas.winfo_width(),canvas.winfo_height()
            if w<20 or h<20: continue
            key=(x,y,w,h)
            if self.canvas_keys[index]==key: continue
            self.canvas_keys[index]=key
            canvas.delete('all')
            cx,cy=w/2,h/2
            radius=max(10,min(w-65,h-65)/2)
            canvas.create_oval(cx-radius,cy-radius,cx+radius,cy+radius,outline='#c7c7c7')
            canvas.create_line(cx-radius,cy,cx+radius,cy,fill='#d2d2d2')
            canvas.create_line(cx,cy-radius,cx,cy+radius,fill='#d2d2d2')
            for text,px,py in [(labels[0],cx,cy-radius-14),(labels[1],cx,cy+radius+14),
                               (labels[2],cx-radius-17,cy),(labels[3],cx+radius+17,cy)]:
                canvas.create_text(px,py,text=text,fill='#777777',font=('Microsoft YaHei UI',9))
            px=cx+radius*x/1000; py=cy-radius*y/1000
            canvas.create_line(cx,cy,px,py,fill='#c74343',width=2)
            canvas.create_oval(px-6,py-6,px+6,py+6,fill='#e34545',outline='#c52a2a')
            canvas.create_text(cx,h-10,text=f'({x:+d}, {y:+d})  指令示意',fill='#7c7c7c',font=('Microsoft YaHei UI',8))
            if self.worker: self.worker.update()
        if not self.closing: self.after(80,self.draw)

    def log(self,text):
        self.logbox.configure(state='normal')
        self.logbox.insert('end',time.strftime('%H:%M:%S')+'  '+text+'\n')
        self.log_lines+=1
        if self.log_lines>300:
            self.logbox.delete('1.0','51.0'); self.log_lines-=50
        self.logbox.see('end'); self.logbox.configure(state='disabled')

    def clear_log(self):
        self.logbox.configure(state='normal'); self.logbox.delete('1.0','end'); self.logbox.configure(state='disabled'); self.log_lines=0

    def save_log(self):
        path=filedialog.asksaveasfilename(parent=self,title='保存测试日志',defaultextension='.txt',filetypes=[('文本日志','*.txt')])
        if path:
            try:
                with open(path,'w',encoding='utf-8') as f: f.write(self.logbox.get('1.0','end-1c'))
            except OSError as exc: messagebox.showerror('保存失败',str(exc),parent=self)

    def on_close(self):
        if self.closing: return
        self.closing=True
        self.set_values(ZERO)
        if self.worker: self.worker.shutdown()
        deadline=time.monotonic()+.6
        def finish():
            if self.worker and self.worker.is_alive() and time.monotonic()<deadline:
                self.after(30,finish)
            else: self.destroy()
        finish()

def main():
    parser=argparse.ArgumentParser(description='STM32G431 MCP4728 串口测试')
    parser.add_argument('--demo',action='store_true',help='明确的离线演示，不打开串口')
    parser.add_argument('--smoke-test',metavar='RESULT_JSON',help='开发自检：仅用离线模拟端口，保存结果后退出')
    args=parser.parse_args()
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    application=App(demo=args.demo or bool(args.smoke_test))
    if args.smoke_test:
        smoke_test(application,Path(args.smoke_test))
    application.mainloop()

def smoke_test(app,path):
    """Test our own Tk widgets and packaged runtime without opening a COM port."""
    start=time.monotonic()
    result={'mode':'offline-only','stages':[],'passed':False}
    stage=[0]
    finished=[False]
    def finish(ok,detail=''):
        if finished[0]: return
        finished[0]=True
        result['passed']=ok
        result['detail']=detail
        result['geometry']=app.geometry()
        result['axis_panels']=len(app.scales)
        result['voltage_bars']=len(app.voltage_bars)
        result['real_port_opened']=bool(app.worker and not app.worker.demo)
        result['final_state']=app.device_state
        result['last_ack_axes']=app.last_snapshot.get('ack_axes')
        result['tk_scaling']=float(app.tk.call('tk','scaling'))
        result['log_tail']=app.logbox.get('end-25l','end-1c')
        result['critical_widget_widths']=[{'text':w.cget('text'),'actual':w.winfo_width(),'requested':w.winfo_reqwidth()} for w in app.axis_labels]
        clipped=[]
        root_x,root_y=app.winfo_rootx(),app.winfo_rooty()
        for w in [app.port_box,app.connect_btn,app.arm_btn,app.once_btn,*app.scales,*app.voltage_labels,*app.canvases]:
            x,y=w.winfo_rootx()-root_x,w.winfo_rooty()-root_y
            if x<0 or y<0 or x+w.winfo_width()>app.winfo_width()+2 or y+w.winfo_height()>app.winfo_height()+2:
                clipped.append({'widget':str(w),'x':x,'y':y,'width':w.winfo_width(),'height':w.winfo_height(),'mapped':bool(w.winfo_ismapped())})
        result['widgets_outside_window']=clipped
        if clipped:
            result['passed']=False
            result['detail']+='；存在窗口之外的控件'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        app.on_close()
    def exception(kind,value,tb):
        import traceback
        finish(False,''.join(traceback.format_exception(kind,value,tb)))
    app.report_callback_exception=exception
    def advance():
        if finished[0]: return
        if time.monotonic()-start>8:
            finish(False,f'timeout stage {stage[0]}, state {app.device_state}')
            return
        if app.worker and not app.worker.demo:
            finish(False,'Real port forbidden in smoke test')
            return
        if stage[0]==0 and app.device_state=='ready':
            result['stages'].append('GUI启动，模拟连接回中成功')
            app.arm(); stage[0]=1
        elif stage[0]==1 and app.device_state=='armed':
            result['stages'].append('使能确认成功')
            app.set_values((250,-350,450,-550)); stage[0]=2
        elif stage[0]==2 and app.last_snapshot.get('ack_axes')==(250,-350,450,-550):
            result['stages'].append('四轴SET/MCU确认成功')
            result['moving_codes']=list(app.last_snapshot['ack_codes'])
            app.set_values(ZERO); stage[0]=3
        elif stage[0]==3 and app.last_snapshot.get('ack_axes')==ZERO:
            result['stages'].append('四轴回中成功')
            app.stop(); stage[0]=4
        elif stage[0]==4 and app.device_state=='ready':
            result['stages'].append('STOP取消使能成功')
            labels_fit=all(w.winfo_width()>=w.winfo_reqwidth() for w in app.axis_labels)
            finish(labels_fit,'关键控制标签宽度通过' if labels_fit else '控制标签宽度不足')
            return
        app.after(30,advance)
    app.after(150,advance)

if __name__=='__main__': main()
