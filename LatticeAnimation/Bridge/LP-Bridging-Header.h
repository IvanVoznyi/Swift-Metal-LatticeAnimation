//
//  LP-Bridging-Header.h
//  Brings the one contract into Swift. `LPShaderCommon.h` is deliberately NOT
//  here — the whole of it is behind `#ifdef __METAL_VERSION__`, so importing it
//  would bring in nothing at all and suggest a coupling that does not exist.
//

#import "LPBridge.h"
