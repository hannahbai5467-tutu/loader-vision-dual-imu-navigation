#ifndef CONTROL_CONFIG_H
#define CONTROL_CONFIG_H

#define UART_BAUD             115200u
#define COMMAND_TIMEOUT_MS    500u
#define RX_PARTIAL_TIMEOUT_MS 100u
#define CONTROL_PERIOD_MS     10u
#define DAC_ADDRESS_7BIT      0x60u
#define DAC_VDD_MV            3300u
#define DAC_LOW_MV            0u
#define DAC_CENTER_MV         1600u
#define DAC_HIGH_MV           3300u

/* Positive command conventions, following the user's reference firmware:
 * drive + = low/forward; steer + = high/right;
 * lift + = high/up; bucket + = low/load. Verify directions on actual hardware.
 */
#define DRIVE_POSITIVE_HIGH   0
#define STEER_POSITIVE_HIGH   1
#define LIFT_POSITIVE_HIGH    1
#define BUCKET_POSITIVE_HIGH  0

#endif
