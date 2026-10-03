/**
 * IPC utilities for communication between Node.js and Python
 */

export interface RequestPayload {
    id: string;
    method: string;
    params: any;
}

export interface ResponsePayload {
    id: string;
    result?: any;
    error?: {
        code: number;
        message: string;
    };
}

export enum ErrorCodes {
    INVALID_REQUEST = -32600,
    METHOD_NOT_FOUND = -32601,
    INVALID_PARAMS = -32602,
    INTERNAL_ERROR = -32603,
    TRANSPORT_ERROR = -32000
}
