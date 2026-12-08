#ifndef APP_H
#define APP_H
void App_Init(void);
void App_Poll(void);
void AppBoard_Init(void);
void AppBoard_FeedWatchdog(void);
void AppBoard_Led(unsigned int armed, unsigned int fault, unsigned int now);
#endif
