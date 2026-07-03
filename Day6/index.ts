//write me a function to add two numbers in typescript
function addNumbers(a: number, b: number): number {
    return a + b;
}
//write me a code to find the factorial of a number in typescript
function factorial(n: number): number {
    if (n < 0) {
        throw new Error("Input must be a non-negative integer");
    }
    if (n === 0 || n === 1) {
        return 1;
    }
    return n * factorial(n - 1);
}
//write me a code to check if a number is prime in typescript
function isPrime(num: number): boolean {
    if (num <= 1) return false;
    if (num <= 3) return true;
    if (num % 2 === 0 || num % 3 === 0) return false;
    for (let i = 5; i * i <= num; i += 6) {
        if (num % i === 0 || num % (i + 2) === 0) {
            return false;
        }
    }
    return true;
}
 //this file is simply a example to understand copilot in VSC