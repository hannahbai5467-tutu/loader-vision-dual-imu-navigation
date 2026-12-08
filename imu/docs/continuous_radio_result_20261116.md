# STM32持续发送固件烧录与实测结果（2026-11-16）

已取消上电65秒停止发送，保留上电5秒启动。完成一次实际写入、全镜像回读和保留区域核验。
原固件已完整备份，验证过程没有擦除启动日志区；启动日志由应用正常追加新启动编号。

|通道|收到包数|最后一帧的上电时间|最大接收间隔|
|---|---:|---:|---:|
|前A10|84|105.537秒|1.283秒|
|后A3|84|106.139秒|1.300秒|

97项软件测试全部通过。实际RF失败片段、SPI错误、编码错误、UART错误和队列丢失均为0；USB接收CRC错误为0。
这是有限时长连续性验证；没有据运行中不同时间的总数宣称完整RF丢包率，也没有完成长时间稳定性测试。
测试接收程序已正常退出。停止电脑接收不会停止STM32发送；人工关闭发送端供电才能停止射频。复位会产生新启动编号并重走5秒延时。

正常使用：
```bash
cd /home/bai/projects/articulated-car-navigation-sim/hardware
bash ./启动IMU监视.sh --no-swd --port /dev/serial/by-path/pci-0000:02:00.0-usb-0:2.1:1.0-port0
```

固件备份与读回：`/home/bai/projects/articulated-car-navigation-sim/hardware/captures/f103_flash/20261116T125142.764310Z`；代码备份：`/home/bai/projects/articulated-car-navigation-sim/hardware/backups/continuous_radio_20261116T123028_389689Z`。
实际镜像SHA-256：`a0a51d25928fd61a85142f5c93e4856d9d1140b05d6f4523589eaa97b5b72208`。
完整核验数据：
```json
{
  "passed": true,
  "source_files_match": true,
  "unexpected_original_source_changes": [],
  "serial_port_owners_after_test": [],
  "receiver_final_status": {
    "kind": "final_status",
    "received_bytes": 5424,
    "stream_invalid_frames": 0,
    "stream_discarded_bytes": 0,
    "trailing_bytes": 16,
    "boot_id": 50,
    "sensors": {
      "front": {
        "present": true,
        "age_since_receive_s": 0.6217583360012213,
        "fresh": true
      },
      "rear": {
        "present": true,
        "age_since_receive_s": 1.2623642699982156,
        "fresh": true
      }
    },
    "counts": {
      "accepted": 169,
      "invalid": 0,
      "duplicates": 0,
      "out_of_order": 0,
      "sequence_gaps": 4889,
      "boot_changes": 0,
      "retired_boot_packets": 0
    }
  },
  "flash_result": {
    "firmware_sha256": "a0a51d25928fd61a85142f5c93e4856d9d1140b05d6f4523589eaa97b5b72208",
    "backup_sha256": "fc0c40e020ff9432d728543de47d63d77bcde634f7f1fe9c5e29e844c7f344a5",
    "readback_matches_image": true,
    "flash_beyond_image_pages_preserved": true,
    "preserved_offset_range": [
      7168,
      30720
    ],
    "boot_journal_changed": true,
    "record_directory": "/home/bai/projects/articulated-car-navigation-sim/hardware/captures/f103_flash/20261116T125142.764310Z"
  },
  "rx_summary": {
    "front": {
      "packets": 84,
      "boot_ids": [
        50
      ],
      "first_source_time_s": 4.980008,
      "last_source_time_s": 105.537159,
      "maximum_receive_gap_s": 1.2830412650000653
    },
    "rear": {
      "packets": 84,
      "boot_ids": [
        50
      ],
      "first_source_time_s": 5.621757,
      "last_source_time_s": 106.138902,
      "maximum_receive_gap_s": 1.3002110089983034
    }
  },
  "radio_final": {
    "profile": 2,
    "boot_id": 50,
    "state": 1,
    "fragments_ok": 339,
    "fragments_failed": 0,
    "packets_completed": 169,
    "encode_errors": 0,
    "spi_errors": 0,
    "end_ms": 0,
    "packets_started": 170,
    "last_status": 46,
    "readback_config_channel_rf_feature": 119946250,
    "readback_en_aa_aw_dynpd": 66305,
    "fragment_gap_us": 300000,
    "init_error": 0,
    "start_ms": 5000
  },
  "sensor_counters_final": {
    "front": {
      "rx_bytes": 86048,
      "valid_frames": 2689,
      "rejected_candidates": 0,
      "uart_errors": 0,
      "queue_drops": 0,
      "mcu_uart_rx_time_us": 107577733,
      "tail_pos": 86048,
      "max_queue_depth": 7
    },
    "rear": {
      "rx_bytes": 86048,
      "valid_frames": 2689,
      "rejected_candidates": 0,
      "uart_errors": 0,
      "queue_drops": 0,
      "mcu_uart_rx_time_us": 107579314,
      "tail_pos": 86048,
      "max_queue_depth": 7
    }
  },
  "source_backup_directory": "/home/bai/projects/articulated-car-navigation-sim/hardware/backups/continuous_radio_20261116T123028_389689Z",
  "test_count": 97,
  "verification_folder": "/home/bai/projects/articulated-car-navigation-sim/hardware/captures/continuous_radio_20261116_attempt2",
  "firmware_bytes": 6772,
  "modified_and_new_source_files": [
    {
      "path": "README.md",
      "before_sha256": "f5d177e5f983388144df2aec8d8ac317e0b6e32ca61a833fe73849fa89aab16c",
      "after_sha256": "abe7747a4a19c754dd4693b29cbf027c01898d319777001bfccdcc71bab34191"
    },
    {
      "path": "docs/continuous_radio_20261116.md",
      "before_sha256": null,
      "after_sha256": "6ad7917c1c7b1f09948c078e6b18ce86bcc15e51ece65cf8320bbe9227f8f60d"
    },
    {
      "path": "docs/IMU_PHASE1_README.md",
      "before_sha256": "a888deb5c6ca22722f8d82540e70bb78253fd23e6c68919cc476fd46893519f3",
      "after_sha256": "50df213098928c4e456598ece8504f9e1da0045123cc104bfcb6f4f71ba134f4"
    },
    {
      "path": "sweeper_hw/monitor_state.py",
      "before_sha256": "0ef69778759ad1fb64da3d1c004cd3f6bf7da704d96ff1afca068198656b0da6",
      "after_sha256": "f24ff453e6e5fc50b3c22dc0bf4aac22aefcf1974b57cc9e512b48dd5451db14"
    },
    {
      "path": "sweeper_hw/monitor_view.py",
      "before_sha256": "4dbbbb94130d18ed6c8581f1452e728174bfea101eddb361174ecee2689a584a",
      "after_sha256": "8663ef42ac88874e9d7ddc9ac89e4eafb13cac36d2e7e961f53968f56a11d9f8"
    },
    {
      "path": "tests/test_monitor.py",
      "before_sha256": "c4542df162c4a8c6c88871a8cc5539a08ede318a101545c03f5661368e12428a",
      "after_sha256": "078dcd64d432503459605079388077e8ce7129de504fc718f579a73b4dee6e99"
    },
    {
      "path": "tests/test_radio_continuous.py",
      "before_sha256": null,
      "after_sha256": "650e580b89e4f9fe2c7768a7eb471de7a0299c2649d0c4a82dcef42be791080f"
    },
    {
      "path": "tests/test_radio_report.py",
      "before_sha256": "203bd088b3aad800dee7df3b056ec6ae9834f6e738b8492cd0e0e469f070ae75",
      "after_sha256": "08aba4cae16445baf71df4b0dba74485f7219a4f591db58cf542841af469dc61"
    },
    {
      "path": "tools/build_f103_capture.py",
      "before_sha256": "ea01c7be7a5bd2414d1beba9e4f93e9f818b85a182884eaed2cc45ddd9e4c4bd",
      "after_sha256": "0783303eb37ed251346dad5a8e0bf86504f06b7ba05ac8de1355f9c00beaeba8"
    },
    {
      "path": "tools/flash_f103_capture.py",
      "before_sha256": "eb6b4492abc87e7de28b88e0d75128c71b7b44bf664ad443630d0c8c0dded482",
      "after_sha256": "5dc6d10618aa09c42080a5e06bdcfdc91927c3244d0166cc1fdca3720884deb5"
    },
    {
      "path": "tools/stlink_readonly.c",
      "before_sha256": "ce3a861da7be6b7686c2e53571e4d79bbe2d91039539c25b9eb481cae93826c0",
      "after_sha256": "cf27c978e822fc29b02ad2f9c5d936baa20faa820fc79fe1c05dcd51b6963ea2"
    },
    {
      "path": "tools/verify_f103_radio.py",
      "before_sha256": "7a5c40a69b4c23966fca87e8b287945b2d79a54b4dc2ada8e95b0992d3a06002",
      "after_sha256": "d86a0e2713c7559e2fd6173fff9a9f4bd53d4d734b954187396c27adca8e8f70"
    },
    {
      "path": "firmware/f103_radio/radio_app.c",
      "before_sha256": "1e481c92f5671e125039e6d1c54a4dd0ab69f8dd451beb976beeda2a3ab5f523",
      "after_sha256": "1e57e3b1da4fd59a949ce02756659e54a4e98f7297409cf69b2d5dcd6d17e2c9"
    }
  ],
  "long_term_stability_tested": false
}
```
